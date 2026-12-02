using YoloDotNet.Enums;

namespace Nadam.YoloDotnet.Inference;

public sealed class ObjectDetector : IDisposable
{
    private readonly InferenceModel _model;

    public ObjectDetector(string modelPath) => _model = new(modelPath, ModelType.ObjectDetection);

    public IReadOnlyList<Detection> Detect(string imagePath, double confidence = 0.25, double iou = 0.7)
    {
        InferenceModel.ValidateThresholds(confidence, iou);
        var yolo = _model.Yolo;
        using var image = InferenceModel.LoadImage(imagePath);
        return yolo.RunObjectDetection(image, confidence, iou)
            .Select(x => new Detection(x.Label.Index, x.Label.Name, x.Confidence, InferenceModel.ToBox(x.BoundingBox)))
            .ToArray();
    }

    public void Dispose() => _model.Dispose();
}
