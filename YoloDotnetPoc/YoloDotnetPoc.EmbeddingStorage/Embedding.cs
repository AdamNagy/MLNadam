namespace YoloDotnetPoc.EmbeddingStorage;

public sealed class Embedding
{
    public const int Dimensions = 512;

    public Guid Id { get; }
    public float[] Vector { get; }
    public string FileName { get; }

    public Embedding(Guid id, float[] vector, string fileName)
    {
        ArgumentNullException.ThrowIfNull(vector);
        ArgumentException.ThrowIfNullOrWhiteSpace(fileName);
        Vector = (float[])vector.Clone();
        Id = id;
        FileName = fileName;
    }
}

public enum DistanceMetric
{
    Cosine,
    Euclidean,
    Manhattan
}

public sealed record SearchResult(Embedding Embedding, double Distance);
