from experiments.plugusb.config import TrainConfig as plug_usbTrainingConfig
from experiments.plugcable.config import TrainConfig as plug_cableTrainingConfig
from experiments.plugram.config import TrainConfig as PlugRamTrainingConfig
from experiments.plugfan.config import TrainConfig as PlugFanTrainingConfig

CONFIG_MAPPING = {
    "plug_usb": plug_usbTrainingConfig,
    "plug_ram": PlugRamTrainingConfig,
    "plug_cable": plug_cableTrainingConfig,
    "plug_fan": PlugFanTrainingConfig,
}
