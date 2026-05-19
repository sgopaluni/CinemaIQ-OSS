"""Source loaders that produce ``Movie`` records."""

from cinemaiq.data.ingestion.imdb import load_imdb_sample
from cinemaiq.data.ingestion.samples import load_samples
from cinemaiq.data.ingestion.tmdb import TMDbClient

__all__ = ["TMDbClient", "load_imdb_sample", "load_samples"]
