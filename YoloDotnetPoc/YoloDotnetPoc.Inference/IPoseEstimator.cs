namespace Nadam.YoloDotnet.Inference;

public interface IPoseEstimator
{
    /// <summary>Reads an encoded image at the stream's current position without closing the caller's stream.</summary>
    IReadOnlyList<Pose> Estimate(Stream imageStream, double confidence = 0.25, double iou = 0.7);
}
