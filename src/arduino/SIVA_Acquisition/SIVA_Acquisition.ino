#include <Wire.h>
#include <HX711.h>

// ============================================================
// SIVA Acquisition Firmware (+/-16g MPU-6050 + HX711)
// ============================================================

const byte MPU_ADDR = 0x68;
const byte HX711_DOUT = 3;
const byte HX711_SCK  = 2;
HX711 scale;

// +/-16g range = 2048 LSB/g (Upgraded from 4g)
const float ACCEL_SENSITIVITY = 2048.0;
const float GRAVITY = 9.80665;
const unsigned long MPU_INTERVAL_US = 10000; // 100 Hz

unsigned long experimentStart = 0;
unsigned long nextMPUSample = 0;

long latestForceRaw = 0;
bool hx711HasReading = false;
bool forceFresh = false;

bool writeMPURegister(byte reg, byte value) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(value);
    return Wire.endTransmission() == 0;
}

bool readMPURegisters(byte startReg, byte count, byte *buffer) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(startReg);
    if (Wire.endTransmission(false) != 0) return false;
    byte received = Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)count);
    if (received != count) return false;
    for (byte i = 0; i < count; i++) buffer[i] = Wire.read();
    return true;
}

bool initializeMPU() {
    Serial.println("INITIALIZING_MPU");
    if (!writeMPURegister(0x6B, 0x00)) return false;
    delay(100);
    // Configure to +/-16g (0x18)
    if (!writeMPURegister(0x1C, 0x18)) return false;
    delay(50);
    Serial.println("MPU_I2C_INITIALIZATION_OK");
    Serial.println("MPU_ACCEL_RANGE_PLUS_MINUS_16G");
    return true;
}

void setup() {
    Serial.begin(115200);
    delay(1000);
    Wire.begin();
    Wire.setClock(400000);

    bool mpuOK = false;
    for (byte attempt = 0; attempt < 10; attempt++) {
        if (initializeMPU()) { mpuOK = true; break; }
        delay(200);
    }
    if (!mpuOK) { Serial.println("ERROR: MPU FAILED"); while(true) delay(1000); }

    scale.begin(HX711_DOUT, HX711_SCK);
    unsigned long hxStart = millis();
    while (!scale.is_ready() && millis() - hxStart < 5000) delay(10);
    
    if (scale.is_ready()) {
        latestForceRaw = scale.read();
        hx711HasReading = true;
    }

    experimentStart = micros();
    nextMPUSample = experimentStart + MPU_INTERVAL_US;

    Serial.println("time_seconds,force_raw,force_fresh,acceleration_mps2");
}

void loop() {
    unsigned long now = micros();
    forceFresh = false;

    if (scale.is_ready()) {
        latestForceRaw = scale.read();
        hx711HasReading = true;
        forceFresh = true;
    }

    if ((long)(now - nextMPUSample) >= 0) {
        nextMPUSample += MPU_INTERVAL_US;
        if ((long)(now - nextMPUSample) >= 0) nextMPUSample = now + MPU_INTERVAL_US;

        byte data[6];
        if (!readMPURegisters(0x3B, 6, data)) return;

        int16_t ax = (int16_t)(((uint16_t)data[0] << 8) | data[1]);
        
        float accelerationG = (float)ax / ACCEL_SENSITIVITY;
        float accelerationMPS2 = accelerationG * GRAVITY;
        float timeSeconds = (micros() - experimentStart) / 1000000.0;

        Serial.print(timeSeconds, 6);
        Serial.print(",");
        if (hx711HasReading) Serial.print(latestForceRaw);
        else Serial.print("NaN");
        Serial.print(",");
        Serial.print(forceFresh ? 1 : 0);
        Serial.print(",");
        Serial.println(accelerationMPS2, 6);
    }
}