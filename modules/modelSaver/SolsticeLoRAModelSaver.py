from modules.model.SolsticeModel import SolsticeModel
from modules.modelSaver.GenericLoRAModelSaver import make_lora_model_saver
from modules.modelSaver.solstice.SolsticeLoRASaver import SolsticeLoRASaver
from modules.util.enum.ModelType import ModelType

SolsticeLoRAModelSaver = make_lora_model_saver(
    ModelType.SOLSTICE,
    model_class=SolsticeModel,
    lora_saver_class=SolsticeLoRASaver,
    embedding_saver_class=None,
)
