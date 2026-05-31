def __getattr__(name):
    if name == "AdroitEnv":
        from .adroit import AdroitEnv
        return AdroitEnv
    if name == "DexArtEnv":
        from .dexart import DexArtEnv
        return DexArtEnv
    if name == "MetaWorldEnv":
        from .metaworld import MetaWorldEnv
        return MetaWorldEnv
    if name == "DexJoCoEnv":
        from .dexjoco import DexJoCoEnv
        return DexJoCoEnv
    raise AttributeError(name)


__all__ = ["AdroitEnv", "DexArtEnv", "MetaWorldEnv", "DexJoCoEnv"]
