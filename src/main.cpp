#include <Arduino.h>
#include <SPI.h>
#include <RadioLib.h>

// Heltec WiFi LoRa 32 V2 onboard SX1276 wiring.
// The default board variant must be confirmed against the physical PCB revision.
static constexpr int PIN_LORA_SCK  = 5;
static constexpr int PIN_LORA_MISO = 19;
static constexpr int PIN_LORA_MOSI = 27;
static constexpr int PIN_LORA_NSS  = 18;
static constexpr int PIN_LORA_DIO0 = 26;
static constexpr int PIN_LORA_DIO1 = 35;
static constexpr int PIN_LORA_RST  = 14;

static constexpr float WMBUS_FREQUENCY_MHZ = 868.95f;

SX1276 radio = new Module(PIN_LORA_NSS, PIN_LORA_DIO0,
                          PIN_LORA_RST, PIN_LORA_DIO1);

void setup() {
  Serial.begin(115200);
  delay(800);
  Serial.println();
  Serial.println(F("APATOR IN-WMBUS / Heltec WiFi LoRa 32 V2"));
  Serial.println(F("Stage 0: radio diagnostic firmware"));
  Serial.printf("Target RF frequency: %.2f MHz\n", WMBUS_FREQUENCY_MHZ);

  SPI.begin(PIN_LORA_SCK, PIN_LORA_MISO, PIN_LORA_MOSI, PIN_LORA_NSS);

  // Deliberately do not start LoRa mode or transmit. The next development
  // step is to validate the SX1276 FSK configuration against captured meter
  // telegrams before implementing a receive loop.
  const int16_t state = radio.beginFSK(WMBUS_FREQUENCY_MHZ);
  if (state == RADIOLIB_ERR_NONE) {
    Serial.println(F("SX1276 FSK initialization OK."));
    Serial.println(F("No packets decoded yet; FSK parameters need validation."));
  } else {
    Serial.printf("SX1276 initialization failed, code: %d\n", state);
  }
}

void loop() {
  delay(1000);
}
