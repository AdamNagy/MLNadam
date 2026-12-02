namespace Nadam.YoloDotnet.ClothingExtraction;

public sealed record ClothingExtractionOptions
{
    public double PoseConfidence { get; init; } = 0.25;
    public double PoseIou { get; init; } = 0.7;
    public double KeyPointConfidence { get; init; } = 0.5;
    public int MinimumCropSize { get; init; } = 16;

    internal void Validate()
    {
        ValidateThreshold(PoseConfidence, nameof(PoseConfidence));
        ValidateThreshold(PoseIou, nameof(PoseIou));
        ValidateThreshold(KeyPointConfidence, nameof(KeyPointConfidence));
        ArgumentOutOfRangeException.ThrowIfLessThan(MinimumCropSize, 1);
    }

    private static void ValidateThreshold(double value, string name)
    {
        if (!double.IsFinite(value) || value < 0 || value > 1)
            throw new ArgumentOutOfRangeException(name, "Must be between 0 and 1.");
    }
}
