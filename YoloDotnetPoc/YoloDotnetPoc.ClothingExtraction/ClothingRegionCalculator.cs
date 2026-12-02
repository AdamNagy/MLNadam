using Nadam.YoloDotnet.Inference;

namespace Nadam.YoloDotnet.ClothingExtraction;

public sealed class ClothingRegionCalculator
{
    private readonly ClothingExtractionOptions _options;

    public ClothingRegionCalculator(PoseKeyPointLayout layout, ClothingExtractionOptions? options = null)
    {
        if (layout != PoseKeyPointLayout.Coco17)
            throw new NotSupportedException("Only the explicitly declared COCO-17 keypoint layout is supported.");
        _options = options ?? new();
        _options.Validate();
    }

    public IReadOnlyList<ClothingRegion> Calculate(Pose pose, int imageWidth, int imageHeight)
    {
        ArgumentNullException.ThrowIfNull(pose);
        ArgumentOutOfRangeException.ThrowIfLessThan(imageWidth, 1);
        ArgumentOutOfRangeException.ThrowIfLessThan(imageHeight, 1);
        if (pose.Label != "person" || pose.KeyPoints.Count != 17)
            throw new NotSupportedException("Clothing extraction requires person poses in COCO-17 order.");
        if (!double.IsFinite(pose.Confidence) || pose.Confidence < 0 || pose.Confidence > 1)
            throw new InvalidDataException("Invalid person confidence.");
        foreach (var point in pose.KeyPoints)
            if (point.Confidence is double value && (!double.IsFinite(value) || value < 0 || value > 1))
                throw new InvalidDataException("Invalid keypoint confidence.");

        return [UpperBody(), LowerBody(), Shoe(ClothingRegionType.LeftShoe, 13, 15),
            Shoe(ClothingRegionType.RightShoe, 14, 16)];

        bool IsReliable(int index) =>
            pose.KeyPoints[index].Confidence is double value && value >= _options.KeyPointConfidence;

        ClothingRegion Missing(ClothingRegionType type, int[] required)
        {
            var available = required.Where(IsReliable).ToArray();
            return new(type, ClothingRegionStatus.InsufficientKeypoints, null, available,
                available.Length == 0 ? null : available.Min(i => pose.KeyPoints[i].Confidence!.Value),
                false, false);
        }

        ClothingRegion Region(ClothingRegionType type, int[] used, double left, double top,
            double right, double bottom, bool degenerate = false)
        {
            var clipped = left < 0 || top < 0 || right > imageWidth || bottom > imageHeight;
            var box = new BoundingBox(
                (int)Math.Clamp(Math.Floor(left), 0, imageWidth),
                (int)Math.Clamp(Math.Floor(top), 0, imageHeight),
                (int)Math.Clamp(Math.Ceiling(right), 0, imageWidth),
                (int)Math.Clamp(Math.Ceiling(bottom), 0, imageHeight));
            var tooSmall = degenerate || box.Right - box.Left < _options.MinimumCropSize
                || box.Bottom - box.Top < _options.MinimumCropSize;
            return new(type, tooSmall ? ClothingRegionStatus.TooSmall : ClothingRegionStatus.Produced,
                box.Right > box.Left && box.Bottom > box.Top ? box : null,
                used, used.Min(i => pose.KeyPoints[i].Confidence!.Value), clipped, true);
        }

        ClothingRegion AroundPoints(ClothingRegionType type, int[] used, double horizontalPadding,
            double topPadding, double bottomPadding, bool degenerate)
        {
            var points = used.Select(i => pose.KeyPoints[i]).ToArray();
            return Region(type, used, points.Min(p => p.X) - horizontalPadding,
                points.Min(p => p.Y) - topPadding, points.Max(p => p.X) + horizontalPadding,
                points.Max(p => p.Y) + bottomPadding, degenerate);
        }

        ClothingRegion UpperBody()
        {
            int[] required = [5, 6, 11, 12];
            if (!required.All(IsReliable))
                return Missing(ClothingRegionType.UpperBody, required);
            var shoulderWidth = Distance(pose.KeyPoints[5], pose.KeyPoints[6]);
            var hipWidth = Distance(pose.KeyPoints[11], pose.KeyPoints[12]);
            var shoulderX = ((double)pose.KeyPoints[5].X + pose.KeyPoints[6].X) / 2;
            var shoulderY = ((double)pose.KeyPoints[5].Y + pose.KeyPoints[6].Y) / 2;
            var hipX = ((double)pose.KeyPoints[11].X + pose.KeyPoints[12].X) / 2;
            var hipY = ((double)pose.KeyPoints[11].Y + pose.KeyPoints[12].Y) / 2;
            var torsoLength = Math.Sqrt(Math.Pow(shoulderX - hipX, 2) + Math.Pow(shoulderY - hipY, 2));
            var used = required.Concat(new[] { 7, 8 }.Where(IsReliable)).ToArray();
            return AroundPoints(ClothingRegionType.UpperBody, used, Math.Max(shoulderWidth, hipWidth) * 0.15,
                torsoLength * 0.18, torsoLength * 0.12, shoulderWidth < 1 || torsoLength < 1);
        }

        ClothingRegion LowerBody()
        {
            int[] required = [11, 12, 13, 14, 15, 16];
            if (!required.All(IsReliable))
                return Missing(ClothingRegionType.LowerBody, required);
            var hipWidth = Distance(pose.KeyPoints[11], pose.KeyPoints[12]);
            var leftLength = Distance(pose.KeyPoints[11], pose.KeyPoints[13])
                + Distance(pose.KeyPoints[13], pose.KeyPoints[15]);
            var rightLength = Distance(pose.KeyPoints[12], pose.KeyPoints[14])
                + Distance(pose.KeyPoints[14], pose.KeyPoints[16]);
            var legLength = (leftLength + rightLength) / 2;
            return AroundPoints(ClothingRegionType.LowerBody, required,
                Math.Max(hipWidth, legLength * 0.3) * 0.15, legLength * 0.05, legLength * 0.05,
                hipWidth < 1 || leftLength < 1 || rightLength < 1);
        }

        ClothingRegion Shoe(ClothingRegionType type, int kneeIndex, int ankleIndex)
        {
            int[] required = [kneeIndex, ankleIndex];
            if (!required.All(IsReliable))
                return Missing(type, required);
            var knee = pose.KeyPoints[kneeIndex];
            var ankle = pose.KeyPoints[ankleIndex];
            var shinLength = Distance(knee, ankle);
            // COCO-17 has no heel/toe points: extend the shin slightly, then search around the ankle.
            var centerX = ankle.X + ((double)ankle.X - knee.X) * 0.15;
            var centerY = ankle.Y + ((double)ankle.Y - knee.Y) * 0.15;
            var radius = shinLength * 0.4;
            return Region(type, required, centerX - radius, centerY - radius,
                centerX + radius, centerY + radius, shinLength < 1);
        }
    }

    private static double Distance(KeyPoint first, KeyPoint second) =>
        Math.Sqrt(Math.Pow((double)first.X - second.X, 2) + Math.Pow((double)first.Y - second.Y, 2));
}
