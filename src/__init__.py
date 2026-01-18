import os
import logging
from .config import config

log_file = os.path.join(config.LOG_DIR, 'system.log')
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s %(name)s %(levelname)s: %(message)s',
    handlers=[
        logging.FileHandler(log_file),
        logging.StreamHandler()
    ]
)

logger = logging.getLogger(__name__)
logger.info("Initialization of the src module and its submodules is complete.")
