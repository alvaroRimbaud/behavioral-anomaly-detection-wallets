"""Preregistered Group A combinations shared by the runner and workflow."""
SEEDS = (42,43,44,45,46)
MODELS = ("IF","AE","LOF")
LEVELS = (0,1,2,5,10,20)
CONFIGS = {"a1-internal":("raw","reduced","full","harmonized_raw","harmonized_hybrid"),
           "a1-external":("external_raw","external_hybrid"),
           "a2":tuple(f"b{x}" for x in LEVELS)}
