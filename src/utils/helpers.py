import os
import json
import logging
def create_directory(path):
    if not os.path.exists(path):
        os.makedirs(path)
