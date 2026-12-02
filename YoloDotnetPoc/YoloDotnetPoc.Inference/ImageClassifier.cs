using YoloDotNet.Enums;

namespace Nadam.YoloDotnet.Inference;

public sealed class ImageClassifier : IDisposable
{
    private readonly InferenceModel _model;

    public ImageClassifier(string modelPath) => _model = new(modelPath, ModelType.Classification);

    public IReadOnlyList<Classification> Classify(string imagePath)
    {
        var yolo = _model.Yolo;
        using var image = InferenceModel.LoadImage(imagePath);
        return yolo.RunClassification(image, Math.Min(5, yolo.OnnxModel.Labels.Length))
            .Select(x => new Classification(x.Label, x.Confidence))
            .ToArray();
    }

    public void Dispose() => _model.Dispose();
}
