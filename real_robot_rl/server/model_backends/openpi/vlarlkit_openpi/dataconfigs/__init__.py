from vlarlkit_openpi.dataconfigs.arx_dataconfig import (
    LeRobotARXDataConfig,
    LeRobotARXTubeDataConfig,
)
DATA_CONFIGS = {
    "arx": LeRobotARXTubeDataConfig,
    "arx_single_view": LeRobotARXDataConfig,
}


def get_data_config(name: str):
    if name not in DATA_CONFIGS:
        raise ValueError(f"Data config {name} not found")
    return DATA_CONFIGS[name]
