using SkiaSharp;
using YoloDotNet.Enums;

namespace Nadam.YoloDotnet.Inference;

public sealed class PoseEstimator : IPoseEstimator, IDisposable
{
    private readonly InferenceModel _model;

    public PoseEstimator(string modelPath) => _model = new(modelPath, ModelType.PoseEstimation);

    public IReadOnlyList<Pose> Estimate(string imagePath, double confidence = 0.25, double iou = 0.7)
    {
        InferenceModel.ValidateThresholds(confidence, iou);
        _ = _model.Yolo;
        using var image = InferenceModel.LoadImage(imagePath);
        return Estimate(image, confidence, iou);
    }

    public IReadOnlyList<Pose> Estimate(Stream imageStream, double confidence = 0.25, double iou = 0.7)
    {
        ArgumentNullException.ThrowIfNull(imageStream);
        InferenceModel.ValidateThresholds(confidence, iou);
        _ = _model.Yolo;
        using var managedStream = new SKManagedStream(imageStream, disposeManagedStream: false);
        using var image = SKBitmap.Decode(managedStream)
            ?? throw new InvalidDataException("Unable to decode image stream.");
        return Estimate(image, confidence, iou);
    }

    private IReadOnlyList<Pose> Estimate(SKBitmap image, double confidence, double iou) =>
        _model.Yolo.RunPoseEstimation(image, confidence, iou)
            .Select(x => new Pose(x.Label.Index, x.Label.Name, x.Confidence, InferenceModel.ToBox(x.BoundingBox),
                x.KeyPoints.Select(k => new KeyPoint(k.X, k.Y, k.Confidence)).ToArray()))
            .ToArray();

    public void Dispose() => _model.Dispose();
}
