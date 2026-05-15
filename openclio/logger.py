import logging
import sys

# Safely import the TOML parser
try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

def _setup_global_logger(config_path="config.toml"):
    """Reads the config and sets up the global logger."""
    config = {}
    try:
        with open(config_path, "rb") as f:
            config = tomllib.load(f).get("logging", {})
    except FileNotFoundError:
        pass # Fallback if config is missing

    # Extract settings from TOML, with safe defaults
    level_str = config.get("level", "INFO").upper()
    log_level = getattr(logging, level_str, logging.INFO)
    log_file = config.get("file", "")

    # Create the global logger
    global_logger = logging.getLogger("openclio")
    global_logger.setLevel(log_level)

    # Prevent duplicate logs if this is somehow called twice
    if not global_logger.handlers:
        # Create a beautiful format: [Timestamp] | [Level] | [File:Function:Line] | Message
        formatter = logging.Formatter(
            fmt="%(asctime)s | %(levelname)-8s | %(filename)s:%(funcName)s:%(lineno)d | %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S"
        )

        # 1. Terminal Output Handler
        console_handler = logging.StreamHandler(sys.stdout)
        console_handler.setFormatter(formatter)
        global_logger.addHandler(console_handler)

        # 2. File Output Handler (if configured in TOML)
        if log_file:
            file_handler = logging.FileHandler(log_file)
            file_handler.setFormatter(formatter)
            global_logger.addHandler(file_handler)

    return global_logger

# Initialize the logger immediately when this file is imported
logger = _setup_global_logger()