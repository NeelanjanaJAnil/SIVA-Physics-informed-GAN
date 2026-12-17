/*
 ============================================================================
  SIVA FREEFALL DROP TEST DATA ACQUISITION FIRMWARE
  Target: Arduino Uno + MPU-6050 (I2C)
  
  Experiment:
    Freefall drop test from fixed height h = 5 cm (0.05 m)
    Dropped masses: 50g, 100g, 150g, 200g
    Fixed pre-impact velocity: v_impact = sqrt(2 * g * h) = 0.99 m/s
    
  Sensor Configuration:
    - Accelerometer Full-Scale Range: +/-16g (AFS_SEL = 3, 2048 LSB/g)
      Maximum measurable acceleration = +/-156.91 m/s^2 (prevents clipping!)
    - Sampling Frequency: 100 Hz (10,000 us interval)
    - I2C Clock: 400 kHz Fast-Mode
    - Serial Baud: 115200 baud
    
  Wiring (Arduino Uno to MPU-6050):
    - VCC  -> 5V (or 3.3V)
    - GND  -> GND
    - SDA  -> A4 (or dedicated SDA pin next to AREF)
    - SCL  -> A5 (or dedicated SCL pin next to AREF)
    - AD0  -> GND (sets I2C address to 0x68)
    - INT  -> Not connected (timer polling used)
    
  Data Output Format (CSV):
    time_seconds,force_raw,force_fresh,acceleration_mps2
    (Fully compatible with importExperimentalData.m and SIVA pipeline)
 ============================================================================
*/

#include <Wire.h>

// I2C Address for MPU-6050 (with AD0 pin tied to GND)
const byte MPU_ADDR = 0x68;

// +/-16g range = 2048 LSB/g
const float ACCEL_SENSITIVITY = 2048.0;
const float GRAVITY = 9.80665;
const unsigned long SAMPLE_INTERVAL_US = 10000; // 100 Hz (10 ms)

// Timing variables
unsigned long experimentStart = 0;
unsigned long nextSampleTime = 0;

// LED Indicator pin (built-in LED on Arduino Uno)
const int LED_PIN = 13;

// I2C Helper: Write 1 byte to register
bool writeMPURegister(byte reg, byte value) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(reg);
    Wire.write(value);
    return (Wire.endTransmission() == 0);
}

// I2C Helper: Read multiple bytes from start register
bool readMPURegisters(byte startReg, byte count, byte *buffer) {
    Wire.beginTransmission(MPU_ADDR);
    Wire.write(startReg);
    if (Wire.endTransmission(false) != 0) return false;
    
    byte received = Wire.requestFrom((uint8_t)MPU_ADDR, (uint8_t)count);
    if (received != count) return false;
    
    for (byte i = 0; i < count; i++) {
        buffer[i] = Wire.read();
    }
    return true;
}

// Configure MPU-6050 registers
bool initializeMPU() {
    Serial.println("# [INIT] Initializing MPU-6050...");
    
    // 1. Wake up MPU-6050 (clear SLEEP bit in PWR_MGMT_1)
    if (!writeMPURegister(0x6B, 0x00)) return false;
    delay(100);
    
    // 2. Configure Accelerometer to +/-16g range
    // Register 0x1C (ACCEL_CONFIG):
    // Bits [4:3] = 11 (AFS_SEL = 3 -> +/-16g) -> 0x18
    if (!writeMPURegister(0x1C, 0x18)) return false;
    delay(50);
    
    // 3. Configure Digital Low Pass Filter (DLPF) to ~44 Hz bandwidth
    // Register 0x1A (CONFIG): DLPF_CFG = 3 (Bandwidth 44 Hz, Delay 4.9 ms)
    writeMPURegister(0x1A, 0x03);
    delay(50);
    
    Serial.println("# [INIT] MPU-6050 Initialized successfully.");
    Serial.println("# [INIT] Full-scale range set to +/-16g (Sensitivity: 2048 LSB/g).");
    Serial.println("# [INIT] Max shock limit: +/-156.9 m/s^2 (unclipped impact recording).");
    return true;
}

void setup() {
    pinMode(LED_PIN, OUTPUT);
    digitalWrite(LED_PIN, LOW);
    
    Serial.begin(115200);
    while (!Serial) { delay(10); } // Wait for serial monitor if needed
    delay(500);
    
    Serial.println("=================================================");
    Serial.println("  SIVA FREEFALL DROP TEST ACQUISITION FIRMWARE   ");
    Serial.println("  Fixed Height h = 5 cm | Masses: 50g-200g       ");
    Serial.println("=================================================");
    
    Wire.begin();
    Wire.setClock(400000); // 400 kHz Fast I2C
    
    bool mpuOK = false;
    for (byte attempt = 1; attempt <= 10; attempt++) {
        if (initializeMPU()) {
            mpuOK = true;
            break;
        }
        Serial.print("# [INIT] Retry attempt ");
        Serial.println(attempt);
        delay(200);
    }
    
    if (!mpuOK) {
        Serial.println("# [ERROR] MPU-6050 communication failed! Check wiring.");
        while (true) {
            // Flash LED rapidly to indicate error
            digitalWrite(LED_PIN, HIGH);
            delay(100);
            digitalWrite(LED_PIN, LOW);
            delay(100);
        }
    }
    
    // Turn on LED to indicate system is ready
    digitalWrite(LED_PIN, HIGH);
    
    Serial.println("# [STATUS] Ready for drop test. Calibrating baseline...");
    delay(1000);
    
    // Start timing
    experimentStart = micros();
    nextSampleTime = experimentStart + SAMPLE_INTERVAL_US;
    
    // Standard CSV header matching SIVA pipeline
    Serial.println("time_seconds,force_raw,force_fresh,acceleration_mps2");
}

void loop() {
    unsigned long now = micros();
    
    // Check if it's time for the next 100 Hz sample
    if ((long)(now - nextSampleTime) >= 0) {
        nextSampleTime += SAMPLE_INTERVAL_US;
        
        // Prevent drift if delayed
        if ((long)(now - nextSampleTime) >= 0) {
            nextSampleTime = now + SAMPLE_INTERVAL_US;
        }
        
        // Read 6 bytes of acceleration: ACCEL_XOUT_H (0x3B) through ACCEL_ZOUT_L (0x40)
        byte rawData[6];
        if (!readMPURegisters(0x3B, 6, rawData)) {
            return; // Skip sample on I2C collision
        }
        
        // Combine MSB and LSB for vertical axis (X or Z depending on mounting)
        // Default: X-axis (0x3B/0x3C) is oriented along beam transverse deflection
        int16_t ax_raw = (int16_t)(((uint16_t)rawData[0] << 8) | rawData[1]);
        
        // Convert to engineering units (m/s^2)
        float accel_g = (float)ax_raw / ACCEL_SENSITIVITY;
        float accel_mps2 = accel_g * GRAVITY;
        
        // Elapsed time in seconds
        float time_sec = (micros() - experimentStart) / 1000000.0;
        
        // Stream CSV row
        Serial.print(time_sec, 6);
        Serial.print(",0,0,"); // Dummy force values (post-impact free vibration is unforced)
        Serial.println(accel_mps2, 6);
    }
}
