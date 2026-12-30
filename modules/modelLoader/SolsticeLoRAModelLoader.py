from modules.model.SolsticeModel import SolsticeModel
from modules.modelLoader.GenericLoRAModelLoader import make_lora_model_loader
from modules.modelLoader.solstice.SolsticeLoRALoader import SolsticeLoRALoader
from modules.modelLoader.solstice.SolsticeModelLoader import SolsticeModelLoader
from modules.util.enum.ModelType import ModelType

SolsticeLoRAModelLoader = make_lora_model_loader(
    model_spec_map={ModelType.SOLSTICE: "resources/sd_model_spec/solstice-lora.json"},
    model_class=SolsticeModel,
    model_loader_class=SolsticeModelLoader,
    lora_loader_class=SolsticeLoRALoader,
    embedding_loader_class=None,
)
