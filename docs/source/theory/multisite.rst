.. _multisite:

Multisite causal discovery
==========================

H² (Heterogeneous Hybrid)
-------------------------

.. warning::

   H² is experimental. Its defaults reproduce the validated research
   pipeline, but the final tier and Meek postprocessing does not guarantee
   that every output is a completed PDAG. Whydra therefore labels the result
   as ``pdag``.

H² learns a graph over the union of variables from multiple datasets with
different columns. A pair is *never observed together* when no dataset
contains both variables. The algorithm records these pairs explicitly rather
than treating their missing entries as ordinary row-wise missing data.

The pipeline combines:

#. C1 bridge completion with EM-glasso, local PC orientation votes, and an
   optional caller-supplied classifier for never-observed pairs;
#. EM covariance completion with a maximum-determinant M-step;
#. native GRaSP with the Gaussian SEM-BIC score on the completed correlation;
#. stage or station pruning, tier orientation, and Meek R1--R3 closure.

Max-det completion identifies a never-observed covariance when the true
precision matrix has a zero for that pair. This is an assumption of the
method, not a general guarantee for arbitrary partially observed data.

Install the optional numerical dependency before running H²:

.. code-block:: console

   python -m pip install "whydra[multisite]"

External C1 classifier
~~~~~~~~~~~~~~~~~~~~~~

``C1GraphBuilder`` and ``H2Search`` accept an optional binary classifier.
It must implement ``predict_proba(X)`` and return two columns per candidate:
``[P(no edge), P(edge)]``. The input columns follow ``MODEL_FEATURES`` order
in ``whydra.algorithms.multisite.c1``. Any preprocessing or calibration must
be part of the supplied classifier.

Without a classifier, C1 does not compute pair features and returns the
bridge graph unchanged. Whydra does not supply a pretrained classifier.
GRaSP paths do not construct or call C1 at all.

Use ``design="ionc"`` with explicit stages. Stage ``-1`` means unknown:

.. code-block:: python

   from whydra.algorithms.multisite import h2_search

   graph = h2_search(
       [site_a, site_b],
       [[0, 1], [1, 2]],
       node_names=["A", "B", "C"],
       design="ionc",
       stages=[0, 1, 2],
   )

Use ``design="chain"`` when dataset order is the known station order. Each
variable receives the first station where it appears. With pruning enabled,
all edges between variables never observed together are removed in this mode.

For ``ionc``, the GRaSP max-det kernel replaces C1 when the fraction of
never-observed pairs with known nonadjacent stages is at least ``tau=0.6``.
For ``chain``, the kernel is always used when pruning is enabled. The selected
basis, co-observation matrix, tiers, C1 diagnostics, and effective sample size
are stored in ``graph.metadata``.
