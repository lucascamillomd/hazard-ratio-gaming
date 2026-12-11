"""Aging-clock scoring with pyaging 0.6.2.

:mod:`hrgaming.scoring.pyaging` builds the input AnnData, applies the unit contract, runs
``pyaging.pred.predict_age``, and records fill and range reports. :mod:`hrgaming.scoring.models`
pins and verifies every Hugging Face file that pyaging downloads. :mod:`hrgaming.scoring.cpgpt`
produces the CpGPT protein proxies that pyaging's ``cpgptgrimage3`` consumes.
"""
