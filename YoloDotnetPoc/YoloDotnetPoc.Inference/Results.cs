namespace Nadam.YoloDotnet.Inference;

public sealed record BoundingBox(int Left, int Top, int Right, int Bottom);

public sealed record Detection(int ClassId, string Label, double Confidence, BoundingBox Box);

public sealed record KeyPoint(int X, int Y, double? Confidence);

public sealed record Pose(int ClassId, string Label, double Confidence, BoundingBox Box, IReadOnlyList<KeyPoint> KeyPoints);

public sealed record Classification(string Label, double Confidence);
