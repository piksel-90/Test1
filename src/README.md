# Firmware source

Initial diagnostic only. This version initializes the SX1276 in FSK mode at 868.95 MHz without enabling packet reception or transmission. It is intentionally not presented as a working wM-Bus decoder.

Next step: determine exact PHY settings and frame format from the APT-WMBUS-NA-1 documentation/captures, then implement an interrupt-driven receive buffer and raw hexadecimal logging.
