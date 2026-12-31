from machine import Pin, PWM
from time import sleep_ms, sleep_us, ticks_ms, ticks_diff
import rp2
import gc
import os
import network
import socket
import json

# ===== USER SETTINGS =====
from device_config import WIFI_SSID, WIFI_PASSWORD, SERVER_IP, DEVICE_API_KEY
if len(DEVICE_API_KEY) < 32:
    raise RuntimeError("Configure DEVICE_API_KEY in device_config.py")
SERVER_PORT = 8000
WIFI_TIMEOUT_MS = 30000
CHUNK_SIZE = 4096
POLL_INTERVAL_MS = 2000

COLOR = True
TEST_PATTERN = False

# Coordinates in the upright 480 x 640 view
ROI_X = 140
ROI_Y = 140
ROI_WIDTH = 240
ROI_HEIGHT = 160

YUV_ORDER = "YUYV"

AUTO_EXPOSURE = False
AUTO_GAIN = False
AUTO_WHITE_BALANCE = False

MANUAL_EXPOSURE = 25
MANUAL_GAIN = 0x00

BRIGHTNESS = 0x00
CONTRAST = 0x40

ENABLE_GAMMA = False
ENABLE_EDGE_ENHANCEMENT = False
ENABLE_NOISE_REDUCTION = True

ENABLE_COLOR_MATRIX = False
INVERT_CHROMA = True

CLOCK_DIVIDER = 0x1F
EXPOSURE_WAIT_MS = 5000

# ===== EXISTING WIRING =====
CAM_SDA, CAM_SCL = 0, 1
CAM_D0, CAM_D7 = 2, 9
CAM_HREF, CAM_XCLK = 11, 13
CAM_RESET, CAM_PWDN = 14, 15
CAM_VSYNC, CAM_PCLK = 16, 17
# Convert upright crop to native sensor coordinates.
if not (0 <= ROI_X and 0 <= ROI_Y and ROI_WIDTH > 0 and ROI_HEIGHT > 0
        and ROI_X + ROI_WIDTH <= 480 and ROI_Y + ROI_HEIGHT <= 640):
    raise ValueError("ROI outside upright 480 x 640 frame")
SX = 640 - ROI_Y - ROI_HEIGHT
SY = ROI_X
SW, SH = ROI_HEIGHT, ROI_WIDTH
if SX % 2 or SW % 2:
    raise ValueError("ROI_Y and ROI_HEIGHT must be even for YUV422")
if YUV_ORDER not in ("YUYV", "YVYU", "UYVY", "VYUY"):
    raise ValueError("Invalid YUV_ORDER")
if not 0 <= MANUAL_EXPOSURE <= 65535 or not 0 <= MANUAL_GAIN <= 255:
    raise ValueError("Invalid manual exposure/gain")
IMAGE_SIZE = SW * SH * 2
FILENAME = ("coffee_test" if TEST_PATTERN else "coffee_photo") + ("_color.ppm" if COLOR else "_gray.pgm")

# ===== CAMERA INITIALIZATION / SCCB =====
reset = Pin(CAM_RESET, Pin.OUT, value=0)
pwdn = Pin(CAM_PWDN, Pin.OUT, value=0)
xclk = PWM(Pin(CAM_XCLK))
xclk.freq(20_000_000)
xclk.duty_u16(32768)
sleep_ms(200)
reset.value(1)
sleep_ms(500)
sda = Pin(CAM_SDA, Pin.OPEN_DRAIN, Pin.PULL_UP)
scl = Pin(CAM_SCL, Pin.OPEN_DRAIN, Pin.PULL_UP)
sda.value(1)
scl.value(1)
sleep_ms(100)
if not sda.value() or not scl.value():
    raise RuntimeError("SCCB line stuck LOW")

def delay():
    sleep_us(50)

def start():
    sda.value(1); scl.value(1); delay()
    sda.value(0); delay(); scl.value(0)

def stop():
    scl.value(0); sda.value(0); delay()
    scl.value(1); delay(); sda.value(1); delay()

def write_byte(v):
    for bit in range(7, -1, -1):
        scl.value(0); sda.value((v >> bit) & 1); delay()
        scl.value(1); delay(); scl.value(0)
    sda.value(1); delay(); scl.value(1); delay()
    ack = sda.value(); scl.value(0)
    return ack

def read_byte():
    v = 0
    sda.value(1)
    for _ in range(8):
        scl.value(0); delay(); scl.value(1); delay()
        v = (v << 1) | sda.value()
    scl.value(0); sda.value(1); delay()
    scl.value(1); delay(); scl.value(0)
    return v

def read_register(reg):
    start(); write_byte(0x42); write_byte(reg); stop()
    sleep_ms(2)
    start(); write_byte(0x43); v = read_byte(); stop()
    return v

def write_register(reg, v):
    start()
    a = write_byte(0x42); b = write_byte(reg); c = write_byte(v)
    stop(); sleep_ms(10)
    if a or b or c:
        print("SCCB warning:", hex(reg), a, b, c)

def update(reg, mask, v):
    write_register(reg, (read_register(reg) & (255 ^ mask)) | (v & mask))

ids = tuple(read_register(r) for r in (0x0A, 0x0B, 0x1C, 0x1D))
print("Camera IDs:", [hex(v) for v in ids])
if ids != (0x76, 0x73, 0x7F, 0xA2):
    raise RuntimeError("Camera identification failed")
write_register(0x12, 0x80)
sleep_ms(500)

# Retain the existing VGA register configuration.
basic = [(0x12,0x00),(0x8C,0x00),(0x11,CLOCK_DIVIDER),
         (0x0C,0x00),(0x3E,0x00),(0x70,0x3A),(0x71,0x35),
         (0x72,0x11),(0x73,0xF0),(0xA2,0x02),
         (0x17,0x13),(0x18,0x01),(0x32,0xB6),
         (0x19,0x02),(0x1A,0x7A),(0x03,0x0A),
         (0x15,0x00),(0x3A,0x04),(0x40,0xC0)]
for r,v in basic:
    write_register(r,v)
for r,v in basic:
    if read_register(r) != v:
        raise RuntimeError("Register mismatch: " + hex(r))

# ===== EXPOSURE AND IMAGE PROCESSING =====
write_register(0x13,0xE0)
for r,v in [(0x00,0),(0x10,0),(0x14,0x18),(0x24,0x95),
            (0x25,0x33),(0x26,0xE3),(0x9F,0x78),(0xA0,0x68),
            (0xA6,0xD8),(0xA7,0xD8),(0xA8,0xF0),(0xA9,0x90),(0xAA,0x94)]:
    write_register(r,v)
if not AUTO_EXPOSURE:
    update(0x04,0x03,MANUAL_EXPOSURE & 3)
    write_register(0x10,(MANUAL_EXPOSURE >> 2) & 255)
    update(0x07,0x3F,(MANUAL_EXPOSURE >> 10) & 0x3F)
if not AUTO_GAIN:
    write_register(0x00,MANUAL_GAIN)
    update(0x03,0xC0,0)
# COM8: AEC bit 0, AWB bit 1, AGC bit 2
write_register(
    0x13,
    0xE0
    | (1 if AUTO_EXPOSURE else 0)
    | (2 if AUTO_WHITE_BALANCE else 0)
    | (4 if AUTO_GAIN else 0)
)
if ENABLE_GAMMA:
    for i,v in enumerate((0x20,0x10,0x1E,0x35,0x5A,0x69,0x76,0x80,0x88,0x8F,0x96,0xA3,0xAF,0xC4,0xD7,0xE8)):
        write_register(0x7A+i,v)
update(0x3D,0x80,0x80 if ENABLE_GAMMA else 0)
# Set UV swap bit to known state; decoder order is separately adjustable.
update(0x3D,0x01,0)
if ENABLE_EDGE_ENHANCEMENT:
    write_register(0x75,0x05); write_register(0x76,0xE1)
    update(0x3F,0x1F,0x08)
update(0x41,0x20,0x20 if ENABLE_EDGE_ENHANCEMENT else 0)
if ENABLE_NOISE_REDUCTION:
    write_register(0x4C,0x08); write_register(0x77,0x01)
update(0x41,0x10,0x10 if ENABLE_NOISE_REDUCTION else 0)
write_register(0x55,BRIGHTNESS)
write_register(0x56,CONTRAST)

# ===== COLOUR CORRECTION MATRIX =====

if ENABLE_COLOR_MATRIX:

    print("\nConfiguring colour matrix...")

    color_matrix = [
        (0x4F, 0x80),
        (0x50, 0x80),
        (0x51, 0x00),
        (0x52, 0x22),
        (0x53, 0x5E),
        (0x54, 0x80),
        (0x58, 0x9E)
    ]

    for reg, value in color_matrix:

        write_register(reg, value)

        actual = read_register(reg)

        print(
            hex(reg),
            "Expected:", hex(value),
            "Actual:", hex(actual),
            "PASS" if actual == value else "FAIL"
        )

# ===== TEST PATTERN =====

update(0x42, 0x08, 0x08 if TEST_PATTERN else 0)

if bool(read_register(0x42) & 8) != TEST_PATTERN:
    raise RuntimeError("Test pattern setting failed")

# ===== EXPOSURE STABILIZATION =====

print("\nAllowing camera to stabilize...")
sleep_ms(EXPOSURE_WAIT_MS)

# ===== COLOUR REGISTER DIAGNOSTICS =====

print("\n===== COLOUR REGISTER DIAGNOSTICS =====")
color_registers = [
    ("COM8", 0x13),
    ("TSLB", 0x3A),
    ("COM13", 0x3D),
    ("COM15", 0x40),
    ("COM16", 0x41),
    ("MTX1", 0x4F),
    ("MTX2", 0x50),
    ("MTX3", 0x51),
    ("MTX4", 0x52),
    ("MTX5", 0x53),
    ("MTX6", 0x54),
    ("MTXS", 0x58),
    ("Blue gain", 0x01),
    ("Red gain", 0x02)
]

for name, reg in color_registers:
    print(name, hex(reg), "=", hex(read_register(reg)))
print("COM8:",hex(read_register(0x13)),"Gain:",hex(read_register(0x00)))
print("Exposure units:", ((read_register(0x07)&63)<<10) | (read_register(0x10)<<2) | (read_register(0x04)&3))
for gpio in range(CAM_D0,CAM_D7+1):
    Pin(gpio,Pin.IN,pull=None)
for gpio in (CAM_HREF,CAM_VSYNC,CAM_PCLK):
    Pin(gpio,Pin.IN,pull=None)

# ===== PIO: SKIP ROWS AND BYTES, CAPTURE RAW YUV422 =====
# 30 instructions; one packed command per selected row.
@rp2.asm_pio(in_shiftdir=rp2.PIO.SHIFT_RIGHT,
             out_shiftdir=rp2.PIO.SHIFT_RIGHT,
             autopush=True,push_thresh=32)
def capture_roi():
    pull(block)
    mov(x,osr)
    wait(0,gpio,16)
    wait(1,gpio,16)
    wait(0,gpio,16)
    label("skip_check")
    jmp(x_dec,"skip_line")
    jmp("setup")
    label("skip_line")
    wait(0,gpio,11)
    wait(1,gpio,11)
    wait(0,gpio,11)
    jmp("skip_check")
    label("setup")
    pull(block)
    mov(y,osr)
    label("line")
    pull(block)
    out(x,16)
    wait(0,gpio,11)
    wait(1,gpio,11)
    label("skip_byte_check")
    jmp(x_dec,"skip_byte")
    jmp("capture_setup")
    label("skip_byte")
    wait(0,gpio,17)
    wait(1,gpio,17)
    jmp("skip_byte_check")
    label("capture_setup")
    out(x,16)
    label("byte")
    wait(0,gpio,17)
    wait(1,gpio,17)
    in_(pins,8)
    jmp(x_dec,"byte")
    wait(0,gpio,11)
    jmp(y_dec,"line")
    label("finished")
    jmp("finished")



def capture_photo():
    gc.collect()
    image = bytearray(IMAGE_SIZE)
    sm = rp2.StateMachine(0,capture_roi,freq=125_000_000,in_base=Pin(CAM_D0))
    sm.active(0); sm.restart()
    while sm.rx_fifo():
        sm.get()
    # Low half: exact skip count. High half: capture count minus one.
    command = ((SW*2-1)<<16) | (SX*2)
    sm.put(SY); sm.put(SH-1)
    queued = 0
    while queued < SH and sm.tx_fifo() < 4:
        sm.put(command); queued += 1

    dma = rp2.DMA()
    ctrl = dma.pack_ctrl(size=2,inc_read=False,inc_write=True,treq_sel=4)
    started = ticks_ms()
    try:
        dma.config(read=sm,write=image,count=IMAGE_SIZE//4,ctrl=ctrl,trigger=True)
        sm.active(1)
        while dma.active():
            while queued < SH and sm.tx_fifo() < 4:
                sm.put(command); queued += 1
            if ticks_diff(ticks_ms(),started)>60000:
                raise RuntimeError("Capture timeout; DMA remaining: " + str(dma.count))
            sleep_us(50)
        if dma.count:
            raise RuntimeError("Incomplete DMA capture")
    finally:
        sm.active(0); dma.active(0); dma.close()
        rp2.PIO(0).remove_program(capture_roi)
    print("Capture ms:",ticks_diff(ticks_ms(),started))

    # ===== ROTATE AND SAVE ONE ROW AT A TIME =====
    # The selected byte order is a decoder setting, not a sensor register.
    y0,u,y1,v = {"YUYV":(0,1,2,3),"YVYU":(0,3,2,1),
                 "UYVY":(1,0,3,2),"VYUY":(1,2,3,0)}[YUV_ORDER]

    def clamp(v):
        return min(255,max(0,v))

    channels = 3 if COLOR else 1
    row = bytearray(ROI_WIDTH*channels)
    header = ("P6" if COLOR else "P5") + "\n{} {}\n255\n".format(ROI_WIDTH,ROI_HEIGHT)
    header = header.encode()
    expected = len(header)+ROI_WIDTH*ROI_HEIGHT*channels
    fs = os.statvfs("/")
    if fs[0]*fs[4] < expected+4096:
        raise RuntimeError("Insufficient flash space")
    hist = [0]*256
    with open(FILENAME,"wb") as f:
        f.write(header)
        for dy in range(ROI_HEIGHT):
            sx = SW-1-dy
            for dx in range(ROI_WIDTH):
                # Same CCW mapping as the working previous script.
                base = (dx*SW + (sx & ~1))*2
                lum = image[base+(y1 if sx&1 else y0)]
                hist[lum] += 1
                if COLOR:
                    cb = image[base+u]-128
                    cr = image[base+v]-128

                    if INVERT_CHROMA:
                        cb = -cb
                        cr = -cr

                    p = dx*3

                    row[p] = clamp(lum+((359*cr)>>8))
                    row[p+1] = clamp(lum-((88*cb+183*cr)>>8))
                    row[p+2] = clamp(lum+((454*cb)>>8))
                else:
                    row[dx] = lum

            f.write(row)
    if os.stat(FILENAME)[6] != expected:
        raise RuntimeError("Unexpected image file size")
    pixels = ROI_WIDTH*ROI_HEIGHT
    print("Saved:",FILENAME,"Bytes:",expected)
    print("Luma average:",sum(i*n for i,n in enumerate(hist))/pixels)
    print("Luma black/white clipping (%):",round(hist[0]*100/pixels,2),round(hist[255]*100/pixels,2))
    print("Luma levels:",sum(1 for n in hist if n))
    del image,row

    gc.collect()
    print("Free heap:",gc.mem_free())
    print("CAPTURE COMPLETE")




wlan = network.WLAN(network.STA_IF)
wlan.active(True)

def ensure_wifi():
    if not wlan.isconnected():
        wlan.connect(WIFI_SSID, WIFI_PASSWORD)
        started = ticks_ms()
        while not wlan.isconnected():
            if ticks_diff(ticks_ms(), started) > WIFI_TIMEOUT_MS:
                print("Wi-Fi status:", wlan.status())
                raise RuntimeError("Wi-Fi connection timeout")
            sleep_ms(500)
        print("Connection time:", ticks_diff(ticks_ms(), started), "ms")
    print("PASS: Wi-Fi connected")
    gc.collect()
    print("Free RAM before upload:", gc.mem_free())


# Handle short writes explicitly.
def write_all(sock, data):
    view = memoryview(data)
    offset = 0
    while offset < len(view):
        n = sock.write(view[offset:])
        if not n:
            raise OSError("Socket write failed")
        offset += n


def upload_image(filename, request_id):
    file_size = os.stat(filename)[6]
    address = socket.getaddrinfo(SERVER_IP, SERVER_PORT)[0][-1]
    connection = socket.socket()
    sent = 0
    started = ticks_ms()
    try:
        connection.settimeout(30)
        connection.connect(address)
        header = (
            "POST /image/upload?request_id={} HTTP/1.0\r\n"
            "Host: {}:{}\r\n"
            "X-API-Key: {}\r\n"
            "Connection: close\r\n"
            "Content-Type: application/octet-stream\r\n"
            "Content-Length: {}\r\n\r\n"
        ).format(request_id, SERVER_IP, SERVER_PORT, DEVICE_API_KEY, file_size)
        write_all(connection, header.encode())
        with open(filename, "rb") as f:
            while True:
                chunk = f.read(CHUNK_SIZE)
                if not chunk:
                    break
                write_all(connection, chunk)
                sent += len(chunk)
        elapsed = ticks_diff(ticks_ms(), started)
        print("Bytes sent:", sent)
        print("Transmission time:", elapsed, "ms")
        if elapsed > 0:
            print("Transfer speed:", round(sent / elapsed, 2), "kB/s")
        response = b""
        while True:
            chunk = connection.recv(1024)
            if not chunk:
                break
            response += chunk
            if len(response) > 8192:
                raise RuntimeError("Response too large")
        print("\n===== SERVER RESPONSE =====")
        print(response.decode())
        head, body = response.split(b"\r\n\r\n", 1)
        status = int(head.split(b"\r\n", 1)[0].split()[1])
        if not (200 <= status < 300) or sent != file_size:
            raise RuntimeError("Image upload failed")
        result = json.loads(body.decode())
        if (result.get("status") != "received" or
                result.get("request_id") != request_id or
                result.get("bytes") != file_size or
                result.get("width") != ROI_WIDTH or
                result.get("height") != ROI_HEIGHT):
            raise RuntimeError("Unexpected server confirmation")
        print("PASS: Image uploaded successfully")
        print("Server filename:", result.get("filename"))
        print("Total request time:", ticks_diff(ticks_ms(), started), "ms")
    finally:
        connection.close()



def poll_request():
    address = socket.getaddrinfo(SERVER_IP, SERVER_PORT)[0][-1]
    conn = socket.socket()
    try:
        conn.settimeout(10)
        conn.connect(address)
        header = ("GET /device/request HTTP/1.0\r\n"
                  "Host: {}:{}\r\nX-API-Key: {}\r\nConnection: close\r\n\r\n").format(
                      SERVER_IP, SERVER_PORT, DEVICE_API_KEY)
        write_all(conn, header.encode())
        response = b""
        while True:
            chunk = conn.recv(1024)
            if not chunk:
                break
            response += chunk
            if len(response) > 8192:
                raise RuntimeError("Response too large")
        head, body = response.split(b"\r\n\r\n", 1)
        if int(head.split(b"\r\n", 1)[0].split()[1]) != 200:
            raise RuntimeError("Polling failed")
        return json.loads(body.decode())
    finally:
        conn.close()


# ===== CONTINUOUS OPERATION =====
# Remember a successfully captured file during upload retries.
captured_id = None
completed_id = None
print("Camera initialized. Waiting for backend requests...")
while True:
    try:
        if not wlan.isconnected():
            ensure_wifi()
        command = poll_request()
        if command.get("capture"):
            request_id = command.get("request_id")
            if not isinstance(request_id, str) or len(request_id) != 32 or any(c not in "0123456789abcdef" for c in request_id):
                raise RuntimeError("Invalid request ID")
            if request_id != completed_id:
                started = ticks_ms()
                if captured_id != request_id:
                    captured_id = None
                    print("\nCapture requested:", request_id)
                    capture_photo()
                    captured_id = request_id
                upload_image(FILENAME, request_id)
                completed_id = request_id
                captured_id = None
                print("Request completed in", ticks_diff(ticks_ms(), started), "ms")
                print("Waiting for next request...")
        else:
            captured_id = None
    except Exception as error:
        print("Operation failed; will retry:", error)
    gc.collect()
    sleep_ms(POLL_INTERVAL_MS)


