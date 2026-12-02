using Nadam.YoloDotnet.Inference;

namespace Nadam.YoloDotnet.ClothingExtraction;

public enum PoseKeyPointLayout { Coco17 }

public enum ClothingRegionType { UpperBody, LowerBody, LeftShoe, RightShoe }

public enum ClothingRegionStatus { Produced, InsufficientKeypoints, TooSmall }

public enum ClothingExtractionStatus { Completed, NoPeopleDetected }

public sealed record ClothingRegion(
    ClothingRegionType Type,
    ClothingRegionStatus Status,
    BoundingBox? Box,
    IReadOnlyList<int> UsedKeyPointIndices,
    double? MinimumKeyPointConfidence,
    bool IsClipped,
    bool IsEstimated,
    string? FileName = null);

public sealed record PersonClothingResult(int PersonIndex, Pose Pose, IReadOnlyList<ClothingRegion> Regions);

public sealed record ClothingExtractionResult(
    ClothingExtractionStatus Status,
    int ImageWidth,
    int ImageHeight,
    IReadOnlyList<PersonClothingResult> People,
    string DiagnosticFileName);
