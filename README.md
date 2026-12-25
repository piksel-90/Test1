# APATOR IN-WMBUS → MQTT Bridge (Heltec WiFi LoRa 32 V2)

Firmware project for passive reception and analysis of APATOR APT-WMBUS-NA-1 telegrams on a Heltec WiFi LoRa 32 V2 (ESP32 + SX1276), then publishing decoded readings to MQTT.

## Target device

- APATOR IN-WMBUS, model APT-WMBUS-NA-1 (device label in supplied photo: 9019220).
- Wireless M-Bus, 868.95 MHz.
- Manufacturer manual documents unidirectional T1 transmission.
- The manufacturer documents proprietary values in the CI field and a proprietary application layer. Generic OMS decoding alone may therefore not decode application payloads.
- Manual nominal reporting cadence: every 10 seconds from 05:00–21:00 and every 60 seconds from 21:00–05:00. Actual device behavior/configuration must be confirmed.

## Hardware

- Heltec WiFi LoRa 32 V2, ESP32 + SX1276, 868–915 MHz variant.
- SX1276 FSK receive capability will be evaluated experimentally. FSK support does not by itself guarantee compatibility with exact modulation, bit rate, deviation, sync, whitening, and packet framing.
- Wireless M-Bus must not be received using LoRa modulation.

## Build

The project is intended to build in GitHub Actions using PlatformIO. No full local IDE is required. Firmware binaries will be uploaded as workflow artifacts.

## Development stages

1. Confirm board variant and radio antenna path.
2. Build and flash a radio diagnostic firmware.
3. Configure SX1276 FSK at 868.95 MHz and capture raw frames.
4. Validate framing and packet checks (CRC/length) against repeated captures.
5. Implement the APATOR application layer using lawful captures and manufacturer documentation.
6. Add AES handling only after confirming whether/how this particular profile encrypts payloads.
7. Publish readings to MQTT with stable topics and Home Assistant discovery.

## Important

This project initially performs passive reception only. It does not transmit, request readings, or alter the meter configuration. Do not publish meter identifiers or encryption keys to public repositories.

## References

- APATOR product page: https://www.apator.com/produkty-i-uslugi/woda-i-cieplo/urzadzenia-do-systemow-zdalnego-odczytu/moduly-wodomierzy-do-systemu-bezprzewodowego/wmbus-apt-wmbus-na-1
- APATOR operating manual: https://api.apator.com/uploads/oferta/woda-i-cieplo/systemy/radiowy/apt-wmbus-na-1/apt-wmbus-na-1-manual.pdf
- PlatformIO board definition: https://docs.platformio.org/en/stable/boards/espressif32/heltec_wifi_lora_32_V2.html
