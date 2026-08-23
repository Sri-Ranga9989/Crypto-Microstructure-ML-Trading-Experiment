"""Structured research logging utility."""

import logging
import os
from pathlib import Path
from typing import Optional


def get_logger(
    name: str = "crypto-ml-thesis",
    log_dir: str = "results/logs",
    log_file: Optional[str] = "experiment.log",
    level: int = logging.INFO,
) -> logging.Logger:
    """
    Get or create a configured logger writing to console and a structured log file.
    
    Args:
        name: Logger name.
        log_dir: Directory where log files are stored.
        log_file: Name of the log file (or None for console-only).
        level: Logging level (e.g. logging.INFO).
        
    Returns:
        Configured logging.Logger instance.
    """
    logger = logging.getLogger(name)
    logger.setLevel(level)
    
    # Avoid adding duplicate handlers if logger already initialized
    if logger.handlers:
        return logger
    
    formatter = logging.Formatter(
        fmt="[%(asctime)s] [%(levelname)s] [%(name)s:%(filename)s:%(lineno)d] %(message)s",
        datefmt="%Y-%m-%d %H:%M:%S",
    )
    
    # Console Handler
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)
    
    # File Handler
    if log_file:
        log_path = Path(log_dir)
        log_path.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_path / log_file, encoding="utf-8")
        file_handler.setLevel(level)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)
        
    return logger
