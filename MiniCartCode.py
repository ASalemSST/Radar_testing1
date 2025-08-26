#!/usr/bin/env python3
"""
Robot drive control via I²C motor driver, with obstacle detection from TI mmWave radar.

- Reads left-stick Y (forward/back) and left-trigger Z (spin) from a gamepad using `inputs`.
- Sends wheel speeds over I²C to a motor controller.
- Runs a background thread to configure/read the radar over UART, parsing detected points.
- If object count exceeds a threshold, driving is inhibited (fail-safe on radar errors).

Hardware/IO assumptions (adjust to your setup):
- I²C bus index 7, device at address 0x34.
- Radar CLI port on /dev/ttyACM0 @ 115200, data port on /dev/ttyACM1 @ 921600.
- Motor speed command is four bytes (m1..m4) with fixed-speed register 0x33.

"""

import smbus
import time
import serial
import threading
import numpy as np
from inputs import get_gamepad

# ---------- I²C motor driver constants ----------
I2C_BUS = 7                 # Linux I²C bus number (e.g., /dev/i2c-7)
ADDR = 0x34                 # I²C address of the motor driver
REG_TYPE = 0x14             # Register: set motor type (device-specific)
REG_POL = 0x15              # Register: set output polarity
REG_SPEED_FIXED = 0x33      # Register: write fixed speeds (4 channels)
MOTOR_TYPE = 3              # Device-specific: type code (e.g., DC motors)
POLARITY = 0                # 0 for normal, 1 if motors wired reversed
MAX_SPD = 70                # Clamp gamepad output to this magnitude (0..255)

# Open I²C and initialize motor controller
bus = smbus.SMBus(I2C_BUS)
time.sleep(0.05)  # small delay to ensure device is ready
bus.write_i2c_block_data(ADDR, REG_TYPE, [MOTOR_TYPE])
bus.write_i2c_block_data(ADDR, REG_POL,  [POLARITY])


def send(m1: float, m2: float, m3: float, m4: float) -> None:
    """Send four motor speed setpoints (0-255 int) to the driver.

    The conversion to int is explicit. Upstream code should ensure
    values are already bounded into the valid range for the controller.
    """
    bus.write_i2c_block_data(
        ADDR, REG_SPEED_FIXED, [int(m1), int(m2), int(m3), int(m4)]
    )


def norm(v: int) -> float:
    """Map an unsigned 8-bit-like value 0..255 to a symmetric range -1..+1.

    The `inputs` library reports ABS_* values in 0..255 for many gamepads.
    Using (v-128)/127 yields roughly -1 at 0, +1 at 255, and ~0 near 128.
    """
    return (v - 128) / 127.0


# ---------- Obstacle flag (shared between threads) ----------
# When set, the drive loop halts the motors (and periodically rechecks).
obstacle_evt = threading.Event()


# ====================== RADAR THREAD ==========================
# Minimal inline versions of the helper functions (as referenced):
# - serialConfig(configFileName)
# - parseConfigFile(configFileName)
# - readAndParseData18xx(Dataport, configParameters)
# These set up/config the radar and parse UART TLV packets into point clouds.

# Hard-coded radar config and serial ports (adjust to your platform)
CFG_FILE = 'chirp.cfg'
CLI_PORT = '/dev/ttyACM0'
DATA_PORT = '/dev/ttyACM1'
OBJ_THRESHOLD = 6  # Number of detected points that triggers STOP


def serialConfig(configFileName: str):
    """Open radar CLI and data ports, then push the .cfg lines over CLI.

    Returns (CLIport, Dataport)
    """
    global CLIport, Dataport

    # Serial ports (Linux/Raspberry Pi). Commented alternatives for Windows.
    CLIport = serial.Serial(CLI_PORT, 115200)
    Dataport = serial.Serial(DATA_PORT, 921600)
    # Windows examples:
    # CLIport = serial.Serial('COM13', 115200)
    # Dataport = serial.Serial('COM12', 921600)

    # Stream the config file to the radar CLI
    config_lines = [line.rstrip('\r\n') for line in open(configFileName)]
    for line in config_lines:
        CLIport.write((line + '\n').encode())
        print(line)  # echo each line for debugging/trace
        time.sleep(0.01)  # small inter-line delay for device parsing

    return CLIport, Dataport


def parseConfigFile(configFileName: str):
    """Parse a mmWave .cfg to extract parameters needed for parsing data.

    Returns a dict with keys used by the UART TLV parser (range/doppler bins,
    resolutions, max range/velocity, etc.). Assumes 4 RX and 3 TX antennas.
    """
    configParameters = {}

    # Load config text
    config = [line.rstrip('\r\n') for line in open(configFileName)]

    # Defaults / readouts
    numRxAnt = 4
    numTxAnt = 3

    # Placeholders filled from profileCfg/frameCfg lines
    startFreq = None
    idleTime = None
    rampEndTime = None
    freqSlopeConst = None
    numAdcSamples = None
    digOutSampleRate = None
    chirpStartIdx = None
    chirpEndIdx = None
    numLoops = None

    for line in config:
        splitWords = line.split(" ")
        if not splitWords:
            continue

        # Profile parameters
        if "profileCfg" in splitWords[0]:
            startFreq = int(float(splitWords[2]))
            idleTime = int(splitWords[3])
            rampEndTime = float(splitWords[5])
            freqSlopeConst = float(splitWords[8])
            numAdcSamples = int(splitWords[10])

            # Round up ADC samples to next power-of-two for FFT sizing
            numAdcSamplesRoundTo2 = 1
            while numAdcSamples > numAdcSamplesRoundTo2:
                numAdcSamplesRoundTo2 *= 2

            digOutSampleRate = int(splitWords[11])

        # Frame parameters
        elif "frameCfg" in splitWords[0]:
            chirpStartIdx = int(splitWords[1])
            chirpEndIdx = int(splitWords[2])
            numLoops = int(splitWords[3])
            # numFrames = int(splitWords[4])      # not used here
            framePeriodicity = float(splitWords[5])  # not used here

    # Derived parameters for parser and scale factors
    numChirpsPerFrame = (chirpEndIdx - chirpStartIdx + 1) * numLoops
    configParameters["numDopplerBins"] = numChirpsPerFrame / numTxAnt
    configParameters["numRangeBins"] = numAdcSamplesRoundTo2
    configParameters["rangeResolutionMeters"] = (
        (3e8 * digOutSampleRate * 1e3) / (2 * freqSlopeConst * 1e12 * numAdcSamples)
    )
    configParameters["rangeIdxToMeters"] = (
        (3e8 * digOutSampleRate * 1e3)
        / (2 * freqSlopeConst * 1e12 * configParameters["numRangeBins"])
    )
    configParameters["dopplerResolutionMps"] = (
        3e8
        / (
            2
            * startFreq
            * 1e9
            * (idleTime + rampEndTime)
            * 1e-6
            * configParameters["numDopplerBins"]
            * numTxAnt
        )
    )
    configParameters["maxRange"] = (300 * 0.9 * digOutSampleRate) / (2 * freqSlopeConst * 1e3)
    configParameters["maxVelocity"] = 3e8 / (
        4 * startFreq * 1e9 * (idleTime + rampEndTime) * 1e-6 * numTxAnt
    )

    return configParameters


# UART TLV parsing utilities rely on a rolling buffer for reassembly
# These are set as globals so both the radar thread and parser can share state
byteBuffer = np.zeros(2**15, dtype='uint8')
byteBufferLength = 0


def readAndParseData18xx(Dataport, configParameters):
    """Consume bytes from `Dataport`, parse TLVs, and return detections.

    Returns (dataOK, frameNumber, detObj) where:
      - dataOK (int)    : 1 if a full packet was parsed, else 0
      - frameNumber (int): frame index from header
      - detObj (dict)   : { "numObj": N, "x": float32[N], "y": ..., "z": ..., "velocity": float32[N] }
    """
    global byteBuffer, byteBufferLength

    # Constants from the mmWave demo UART protocol
    MMWDEMO_UART_MSG_DETECTED_POINTS = 1
    MMWDEMO_UART_MSG_RANGE_PROFILE = 2
    maxBufferSize = 2**15
    magicWord = [2, 1, 4, 3, 6, 5, 8, 7]

    # State for this call
    magicOK = 0
    dataOK = 0
    frameNumber = 0
    detObj = {}

    # Pull any pending bytes from the serial buffer
    readBuffer = Dataport.read(Dataport.in_waiting)
    byteVec = np.frombuffer(readBuffer, dtype='uint8')
    byteCount = len(byteVec)

    # Append to rolling buffer (unless it would overflow)
    if (byteBufferLength + byteCount) < maxBufferSize:
        byteBuffer[byteBufferLength:byteBufferLength + byteCount] = byteVec[:byteCount]
        byteBufferLength += byteCount

    # Try to find magic word and validate a complete packet
    if byteBufferLength > 16:
        possibleLocs = np.where(byteBuffer == magicWord[0])[0]

        startIdx = []
        for loc in possibleLocs:
            check = byteBuffer[loc:loc + 8]
            if np.all(check == magicWord):
                startIdx.append(loc)

        if startIdx:
            # Drop bytes before first magic index to keep buffer aligned
            if 0 < startIdx[0] < byteBufferLength:
                byteBuffer[: byteBufferLength - startIdx[0]] = byteBuffer[startIdx[0] : byteBufferLength]
                byteBuffer[byteBufferLength - startIdx[0] :] = np.zeros(
                    len(byteBuffer[byteBufferLength - startIdx[0] :]), dtype='uint8'
                )
                byteBufferLength -= startIdx[0]

            if byteBufferLength < 0:
                byteBufferLength = 0

            word = [1, 2**8, 2**16, 2**24]
            totalPacketLen = np.matmul(byteBuffer[12:12 + 4], word)

            if (byteBufferLength >= totalPacketLen) and (byteBufferLength != 0):
                magicOK = 1

    # Parse the packet if we have one fully buffered
    if magicOK:
        word = [1, 2**8, 2**16, 2**24]
        idX = 0  # running index through buffer

        # ---- Frame header ----
        magicNumber = byteBuffer[idX:idX + 8]; idX += 8
        version = format(np.matmul(byteBuffer[idX:idX + 4], word), 'x'); idX += 4
        totalPacketLen = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4
        platform = format(np.matmul(byteBuffer[idX:idX + 4], word), 'x'); idX += 4
        frameNumber = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4
        timeCpuCycles = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4
        numDetectedObj = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4
        numTLVs = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4
        subFrameNumber = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4

        # ---- TLVs ----
        for _ in range(numTLVs):
            tlv_type = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4
            tlv_length = np.matmul(byteBuffer[idX:idX + 4], word); idX += 4

            if tlv_type == MMWDEMO_UART_MSG_DETECTED_POINTS:
                # Pre-allocate arrays for points
                x = np.zeros(numDetectedObj, dtype=np.float32)
                y = np.zeros(numDetectedObj, dtype=np.float32)
                z = np.zeros(numDetectedObj, dtype=np.float32)
                velocity = np.zeros(numDetectedObj, dtype=np.float32)

                for obj_i in range(numDetectedObj):
                    x[obj_i] = byteBuffer[idX:idX + 4].view(np.float32)[0]; idX += 4
                    y[obj_i] = byteBuffer[idX:idX + 4].view(np.float32)[0]; idX += 4
                    z[obj_i] = byteBuffer[idX:idX + 4].view(np.float32)[0]; idX += 4
                    velocity[obj_i] = byteBuffer[idX:idX + 4].view(np.float32)[0]; idX += 4

                detObj = {
                    "numObj": numDetectedObj,
                    "x": x,
                    "y": y,
                    "z": z,
                    "velocity": velocity,
                }
                dataOK = 1

        # Drop the processed packet from the rolling buffer
        if idX > 0 and byteBufferLength > idX:
            shiftSize = totalPacketLen
            byteBuffer[: byteBufferLength - shiftSize] = byteBuffer[shiftSize:byteBufferLength]
            byteBuffer[byteBufferLength - shiftSize :] = np.zeros(
                len(byteBuffer[byteBufferLength - shiftSize :]), dtype='uint8'
            )
            byteBufferLength -= shiftSize
            if byteBufferLength < 0:
                byteBufferLength = 0

    return dataOK, frameNumber, detObj


def radar_thread():
    """Background thread configuring radar and updating `obstacle_evt`.

    - Sets up UART ports and parses config using the helpers above.
    - Reads packets as fast as ~50 Hz and triggers/clears the obstacle flag
      based on the current number of detected points.
    - On any exception, prints an error and SETS the flag (fail-safe stop).
    """
    CLI, DATA = serialConfig(CFG_FILE)
    cfg = parseConfigFile(CFG_FILE)

    # Ensure the parser globals are initialized freshly for this run
    global byteBuffer, byteBufferLength
    byteBuffer = np.zeros(2**15, dtype='uint8')
    byteBufferLength = 0

    try:
        while True:
            ok, _, det = readAndParseData18xx(DATA, cfg)
            if ok:
                cnt = det["numObj"]
                if cnt >= OBJ_THRESHOLD:
                    obstacle_evt.set()     # too many returns → STOP
                else:
                    obstacle_evt.clear()   # otherwise allow motion
            time.sleep(0.02)  # ~50 Hz
    except Exception as e:
        print("Radar thread error:", e)
        obstacle_evt.set()  # fail-safe: stop if radar fails


# Start radar processing in the background (daemon → stops with main)
threading.Thread(target=radar_thread, daemon=True).start()


# ======================== DRIVE LOOP ===========================
print("LS‑Y = fwd/back | LS‑Z = spin  (Ctrl‑C quits)")
ly = 0.0  # forward/back from left stick Y (normalized -1..1)
rx = 0.0  # spin from left trigger/axis Z (normalized -1..1)

try:
    while True:
        # Drain all pending gamepad events each cycle
        for e in get_gamepad():
            if e.code == 'ABS_Y':
                ly = norm(e.state)
            elif e.code == 'ABS_Z':
                rx = norm(e.state)

        # Safety: if radar sees too many points, stop immediately
        if obstacle_evt.is_set():
            send(0, 0, 0, 0)
            time.sleep(0.02)
            continue  # skip motion computation this tick

        # Differential drive mixing: fwd/back combined with in-place turn
        fwd = ly * MAX_SPD
        turn = rx * MAX_SPD

        # Assuming wheel order [front-left, front-right, rear-left, rear-right]
        # with same mixing for a skid-steer or 4-wheel diff-drive base.
        send(fwd + turn,  # left side increases when turning right
             fwd - turn,  # right side decreases when turning right
             fwd + turn,
             fwd - turn)

        time.sleep(0.02)  # ~50 Hz control loop

except KeyboardInterrupt:
    # Graceful shutdown on Ctrl-C
    pass
finally:
    # Ensure motors are stopped regardless of how we exit
    send(0, 0, 0, 0)
    print("\nStopped.")
