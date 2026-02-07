from app.domain.enums import PipelineType
from app.stages.common.zip_input import ExtractZipStage, BuildSegmentsStage
from app.stages.common.augment_dataset import BuildAugDatasetStage
from app.stages.common.zip_output import ZipDatasetStage
from app.stages.inference.segment import SegmentStage
from app.stages.inference.augment import AugmentStage
from app.stages.inference.segment_zip import SegmentZipStage
from app.stages.inference.classify_fanout import ClassifyFanoutStage
from app.stages.training.prepare import PrepareStage
from app.stages.training.train import TrainStage
from app.stages.training.evaluate import EvaluateStage
from app.stages.training.export import ExportStage
from app.stages.training.train_sku import TrainSkuStage

PIPELINES = {
    PipelineType.INFERENCE.value: [SegmentStage(), AugmentStage(), ClassifyFanoutStage()],
    PipelineType.TRAINING.value: [ExtractZipStage(), TrainSkuStage()],
    PipelineType.AUGMENTATION.value: [ExtractZipStage(), BuildSegmentsStage(), AugmentStage()],
    PipelineType.SEGMENTATION.value: [ExtractZipStage(), SegmentZipStage()],
    PipelineType.AUGMENTATION_DATASET.value: [ExtractZipStage(), BuildSegmentsStage(), AugmentStage(), BuildAugDatasetStage(), ZipDatasetStage()],
}
