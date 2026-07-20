import hashlib
import json
import shutil
from datetime import datetime
from pathlib import Path

import pandas as pd

from src.logger import logger
from src.config import (
    VERSION_DIR,
    METADATA_DIR,
    VERSION_METADATA_FILE
)


class DataVersioning:

    def __init__(self, dataset_path):

        self.dataset_path = Path(dataset_path)

        VERSION_DIR.mkdir(parents=True, exist_ok=True)
        METADATA_DIR.mkdir(parents=True, exist_ok=True)

    # ---------------------------------------------------------
    # Calculate SHA256 Hash
    # ---------------------------------------------------------
    def calculate_hash(self):

        sha256 = hashlib.sha256()

        with open(self.dataset_path, "rb") as file:

            while True:

                chunk = file.read(4096)

                if not chunk:
                    break

                sha256.update(chunk)

        return sha256.hexdigest()

    # ---------------------------------------------------------
    # Read Existing Metadata
    # ---------------------------------------------------------
    def load_metadata(self):

        if VERSION_METADATA_FILE.exists():

            with open(VERSION_METADATA_FILE, "r") as file:

                return json.load(file)

        return []

    # ---------------------------------------------------------
    # Save Metadata
    # ---------------------------------------------------------
    def save_metadata(self, metadata):

        with open(VERSION_METADATA_FILE, "w") as file:

            json.dump(
                metadata,
                file,
                indent=4
            )

    # ---------------------------------------------------------
    # Get Next Version Number
    # ---------------------------------------------------------
    def get_next_version(self):

        metadata = self.load_metadata()

        if len(metadata) == 0:

            return 1

        return metadata[-1]["version"] + 1

    # ---------------------------------------------------------
    # Check Whether Dataset Changed
    # ---------------------------------------------------------
    def dataset_changed(self):

        metadata = self.load_metadata()

        if len(metadata) == 0:

            return True

        latest_hash = metadata[-1]["checksum"]

        current_hash = self.calculate_hash()

        return latest_hash != current_hash

    # ---------------------------------------------------------
    # Create Dataset Version
    # ---------------------------------------------------------
    def create_version(self):

        if not self.dataset_changed():

            logger.info("Dataset has not changed.")
            logger.info("Skipping Version Creation.")

            print("Dataset unchanged. Version creation skipped.")

            return

        version = self.get_next_version()

        destination = VERSION_DIR / f"dataset_v{version}.csv"

        shutil.copy2(
            self.dataset_path,
            destination
        )

        df = pd.read_csv(self.dataset_path)

        metadata = self.load_metadata()

        metadata.append({

            "version": version,

            "dataset_name": destination.name,

            "created_at": datetime.now().strftime(
                "%Y-%m-%d %H:%M:%S"
            ),

            "rows": len(df),

            "columns": len(df.columns),

            "checksum": self.calculate_hash()

        })

        self.save_metadata(metadata)

        logger.info(
            f"Dataset Version v{version} Created Successfully."
        )

        print(
            f"Dataset Version v{version} Created Successfully."
        )

    # ---------------------------------------------------------
    # Run Versioning
    # ---------------------------------------------------------
    def run(self):

        logger.info("=" * 60)
        logger.info("DATA VERSIONING STARTED")
        logger.info("=" * 60)

        self.create_version()

        logger.info("=" * 60)
        logger.info("DATA VERSIONING COMPLETED")
        logger.info("=" * 60)