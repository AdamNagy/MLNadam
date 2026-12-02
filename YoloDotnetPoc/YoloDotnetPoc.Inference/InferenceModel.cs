using System.Text.Json;
using SkiaSharp;
using YoloDotNet;
using YoloDotNet.Enums;
using YoloDotNet.ExecutionProvider.Cpu;
using YoloDotNet.Models;

namespace Nadam.YoloDotnet.Inference;

internal sealed class InferenceModel : IDisposable
{
    private readonly Yolo _yolo;
    private bool _disposed;

    public InferenceModel(string modelPath, ModelType expectedType)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(modelPath);
        if (!File.Exists(modelPath))
            throw new FileNotFoundException("ONNX model not found.", modelPath);

        var provider = new CpuExecutionProvider(modelPath);
        Yolo? yolo = null;
        try
        {
            yolo = new Yolo(new YoloOptions { ExecutionProvider = provider, ImageResize = ImageResize.Proportional });
            if (yolo.OnnxModel.ModelType != expectedType)
                throw new ArgumentException($"Expected a {expectedType} model, but loaded {yolo.OnnxModel.ModelType}.", nameof(modelPath));

            var model = yolo.OnnxModel;
            if (expectedType == ModelType.ObjectDetection && model.ModelVersion == ModelVersion.V26)
            {
                var shape = model.OutputShapes.First().Value;
                if (shape.Length != 3 || shape[0] != 1 || shape[2] != 6)
                    throw new NotSupportedException("YOLO26 detection requires an end-to-end ONNX output of shape [1, N, 6]. Re-export with end2end=True.");
            }

            if (expectedType == ModelType.PoseEstimation)
            {
                if (!model.CustomMetaData.TryGetValue("kpt_shape", out var shapeText))
                    throw new NotSupportedException("Pose models must contain kpt_shape metadata.");
                var shape = JsonSerializer.Deserialize<int[]>(shapeText);
                if (shape is not [> 0, 3])
                    throw new NotSupportedException("Only pose models with three values (x, y, confidence) per keypoint are supported by YoloDotNet.");
                var output = model.OutputShapes.First().Value;
                var supported = model.ModelVersion == ModelVersion.V26
                    ? output.Length == 3 && output[0] == 1 && output[2] == 6 + shape[0] * 3
                    : output.Length == 3 && output[0] == 1
                        && output[1] == 4 + model.Labels.Length + shape[0] * 3
                        && output[1] / 3 - model.Labels.Length == shape[0];
                if (!supported)
                    throw new NotSupportedException("The pose output shape is not supported by YoloDotNet for this model.");
            }
            _yolo = yolo;
        }
        catch
        {
            if (yolo is not null)
                yolo.Dispose();
            else
                provider.Dispose();
            throw;
        }
    }

    public Yolo Yolo
    {
        get
        {
            ObjectDisposedException.ThrowIf(_disposed, this);
            return _yolo;
        }
    }

    public static SKBitmap LoadImage(string imagePath)
    {
        ArgumentException.ThrowIfNullOrWhiteSpace(imagePath);
        using var stream = File.OpenRead(imagePath);
        return SKBitmap.Decode(stream) ?? throw new InvalidDataException($"Unable to decode image: {imagePath}");
    }

    public static void ValidateThresholds(double confidence, double iou)
    {
        if (!double.IsFinite(confidence) || confidence < 0 || confidence > 1)
            throw new ArgumentOutOfRangeException(nameof(confidence), "Must be between 0 and 1.");
        if (!double.IsFinite(iou) || iou < 0 || iou > 1)
            throw new ArgumentOutOfRangeException(nameof(iou), "Must be between 0 and 1.");
    }

    public static BoundingBox ToBox(SKRectI box) => new(box.Left, box.Top, box.Right, box.Bottom);

    public void Dispose()
    {
        if (_disposed) return;
        _disposed = true;
        _yolo.Dispose();
    }
}
