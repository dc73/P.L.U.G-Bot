import asyncio

from viam.module.module import Module

from models.pill_barcode import PillBarcode  # noqa: F401
from models.pill_qr import PillQRClassifier  # noqa: F401
from models.simjam_test import SimJamTest  # noqa: F401

if __name__ == "__main__":
    asyncio.run(Module.run_from_registry())
