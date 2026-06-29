from ml.models.base import BaseRecommender
from ml.models.fm import FMRecommender
from ml.models.funksvd import FunkSVDRecommender
from ml.models.itemcf import ItemCFRecommender
from ml.models.lr import LRRecommender
from ml.models.popular import PopularRecommender, RandomRecommender
from ml.models.usercf import UserCFRecommender

_REGISTRY = {
    "popular": PopularRecommender,
    "random": RandomRecommender,
    "usercf": UserCFRecommender,
    "itemcf": ItemCFRecommender,
    "funksvd": FunkSVDRecommender,
    "lr": LRRecommender,
    "fm": FMRecommender,
}


def get_recommender(name: str, **kwargs) -> BaseRecommender:
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"Unknown recommender: {name}")
    return _REGISTRY[key](**kwargs)
