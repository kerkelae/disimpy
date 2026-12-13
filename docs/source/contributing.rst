************
Contributing
************

Contributions to Disimpy are warmly welcomed.

If you want to discuss ideas before writing code, please open an `issue on
GitHub <https://github.com/kerkelae/disimpy/issues>`_, and we'll discuss how to
continue. GitHub issues are also a great way to inform the developers about
any bugs or problems you may encounter.

Development workflow
####################

If you already have a well-defined idea or want to make small changes (fix
typos, improve documentation, etc.), please follow the steps below:

1. Fork the `repository on GitHub <https://github.com/kerkelae/disimpy/>`_.
2. Clone your fork:

.. code-block::

    git clone git@github.com:YOUR-USERNAME/disimpy.git

3. Configure Git to sync your fork with the main repo:

.. code-block::

    git remote add upstream https://github.com/kerkelae/disimpy.git

4. Create a branch with a name that describes your contribution:

.. code-block::

    git checkout -b BRANCH-NAME

5. Write code, commit changes, and push to your fork on GitHub.

6. Open a pull request `on GitHub <https://github.com/kerkelae/disimpy/>`_.

GitHub docs provide more information on `forking a repository
<https://docs.github.com/en/get-started/quickstart/fork-a-repo>`_ and `creating
pull requests
<https://docs.github.com/en/pull-requests/collaborating-with-pull-requests/
proposing-changes-to-your-work-with-pull-requests/creating-a-pull-request-from-
a-fork>`_.

.. tip::

   When making changes to the code, install the package in editable mode
   with the development dependencies by executing the following in the root
   directory of the repository (pip 25.1 or later):

   .. code-block::

        pip install -e ".[cu13]" --group dev

Code style
##########

All code should be linted and formatted with `Ruff
<https://docs.astral.sh/ruff/>`_ using the settings in :code:`pyproject.toml`:

.. code-block::

   ruff check .
   ruff format .

All code should be documented following the `Numpy docstring conventions
<https://numpydoc.readthedocs.io/en/latest/format.html>`_ (except trivial
internal functions).

Tests
#####

It is important to make sure that your changes have not broken
anything by running all tests:

.. code-block::

   python -m pytest

The simulation tests need an NVIDIA GPU. CI does not run the tests, so run
them before you open a pull request.

Documentation
#############

If you make changes to the documentation, you should build it locally to
confirm that it works as expected by executing the following in
``docs``:

.. code-block::

    make clean
    make html

This will generate a local copy of the documentation in ``docs/_build/html``.
Once the changes are merged with the main branch, the online documentation is
automatically updated. Requirements for generating the documentation locally
are in the ``docs`` dependency group of ``pyproject.toml``, and they can be
installed with pip:

.. code-block::

    pip install --group docs

The build also needs `pandoc <https://pandoc.org/installing.html>`_. The build
does not run the notebooks, so if a change affects the results in a notebook,
run the notebook again on a GPU and commit it with its outputs.

Releases
########

To make a release, set the version in :code:`pyproject.toml`. Push a tag that
is the version with the prefix :code:`v`. Put a pre-release tag, for example
:code:`v0.4.0rc1` or :code:`v0.4.0.dev1`, on the release branch. The release
workflow publishes a pre-release only to TestPyPI. Put a final tag, for example
:code:`v0.4.0`, on :code:`main` after the merge. The release workflow publishes
a final release to TestPyPI, PyPI, and GitHub Releases.
