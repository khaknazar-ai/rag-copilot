import fnmatch

from app.cache.redis_cache import NoOpCache, RedisCache


class FakeRedis:
    def __init__(self, keys):
        self.keys = set(keys)

    def scan_iter(self, match):
        return iter([key for key in self.keys if fnmatch.fnmatch(key, match)])

    def delete(self, *keys):
        self.keys -= set(keys)
        return len(keys)


def redis_cache(keys):
    cache = RedisCache.__new__(RedisCache)
    cache.client = FakeRedis(keys)
    return cache


def test_reindexing_clears_only_chat_answers():
    cache = redis_cache({"chat:a", "chat:b", "session:c"})
    assert cache.clear_chat_responses() == 2
    assert cache.client.keys == {"session:c"}


def test_clearing_an_empty_cache_is_safe():
    assert redis_cache(set()).clear_chat_responses() == 0
    assert NoOpCache().clear_chat_responses() == 0
