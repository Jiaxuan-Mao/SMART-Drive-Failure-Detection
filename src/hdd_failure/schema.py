"""The raw SMART inputs retained from the original research prototype."""

SMART_IDS = (5, 9, 187, 188, 193, 194, 197, 198, 241, 242)
SMART_COLUMNS = [f"smart_{number}_raw" for number in SMART_IDS]
METADATA_COLUMNS = ["date", "serial_number", "model", "failure"]
