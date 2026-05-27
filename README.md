# About This Fork

Fork of the [sqlmesh project](https://github.com/SQLMesh/sqlmesh), customized and maintained by Tryg Forsikring.

# Development Workflow

1. Create a feature branch in this fork.  During development, specify this fork branch as a dependency in your corresponding `platform-source` repo feature branch.
2. Open an MR in this fork for your branch with an informative description.
3. After merging to the main branch of this fork, create a Git tag on main to release a new version.  
   Use tag pattern: `<original_sqlmesh_version>.post<tryg_release_number>`  
   Example: `v0.234.0.post1`
4. Before merging your `platform-source` feature branch into its master branch, update the dependency reference. 
Change it from pointing to your fork's feature branch to pointing to the newly created tag on this fork's main branch.

## Dependency example (use this in `platform-source` repo):

```toml
dependencies = [
  # During development: refer to your branch
  "sqlmesh[databricks,trino] @ git+https://gitlab.devops.prdroot.net/service/dwh/edh/tryg360-universe/sqlmesh.git@<your_branch_name>",

  # After release: refer to the tagged version
  "sqlmesh[databricks,trino] @ git+https://gitlab.devops.prdroot.net/service/dwh/edh/tryg360-universe/sqlmesh.git@v0.234.0.post1",
  ...
]
```

# Versioning

## Fork versioning

Fork versioning is a bit special compared to the standard [semver](https://semver.org/) and [PyPA versioning specification](https://packaging.python.org/en/latest/specifications/version-specifiers/).

If we released normal `major.minor.patch` versions/tags such as `0.235.0` or `0.235.1`, they could conflict with upstream SQLMesh versions.
Instead, we find it practical to keep the upstream SQLMesh version and append a fork release suffix.

Our fork tags include a `.post<number>` suffix: `<original_sqlmesh_version>.post<tryg_release_number>`, e.g. `v0.234.0.post1`.

This format is compliant with the PyPA versioning specification and represents Tryg post-releases based on the corresponding upstream SQLMesh version.

In the future, if we need multiple fork releases with our own major/minor/patch categorization,
we may consider a local version identifier such as `0.234.0+tryg.0.1.2`, provided that our package distribution tooling supports it.
Note: the `-` form (`v0.234.0-tryg.0.1.2`) version might not be PyPA compliant.

## SQLMesh State Store Version

By default, the SQLMesh state store version is derived from the release tags. This would normally cause a state store migration, forcing us to run `sqlmesh migrate` for each new fork release.

Since fork tags include a `.post<number>` suffix (e.g. `v0.234.0.post1`), to prevent unnecessary migrations we strip the `.post<number>` suffix when determining the state store version.

For example: `v0.234.0.post1` -> `v0.234.0`

This way, migrations are avoided between fork releases that share the same base version. A migration is only required when we rebase the fork onto a new upstream SQLMesh version, for example from `0.234.0` to `0.235.0`.

> Note 1:  In the `platform-source` repo, full tags including the .post<number> suffix (e.g. `v0.234.0.post1`) should still be used as dependencies.

> Note 2: Fork-only releases should not introduce changes that require a migration (adding a new migration script to [migrations](https://gitlab.devops.prdroot.net/service/dwh/edh/tryg360-universe/sqlmesh/-/blob/main/sqlmesh/migrations?ref_type=heads) or bumping sqlglot major.minor version).
> If such change is necessary, please refer to this [issue](https://gitlab.devops.prdroot.net/service/dwh/edh/tryg360-universe/sqlmesh/-/issues/4).

# How to Update Fork from the Original Repository

Our fork contains changes on top of the original project: [https://github.com/SQLMesh/sqlmesh](https://github.com/SQLMesh/sqlmesh). To keep our fork up to date, follow these steps:

```bash
# Setup: Add upstream remote (if not done yet) and fetch tags
git remote add upstream https://github.com/SQLMesh/sqlmesh.git
git fetch upstream --tags
```

### Method 1: Rebase onto the upstream release tag
```
# Backup current main both locally and remotely
git checkout main
git branch backup-main-before-rebase-$(date +%Y%m%d)
git push origin backup-main-before-rebase-$(date +%Y%m%d)

# Rebase and force push
git rebase <release_tag>
git push --force-with-lease origin main
```
Notes:
1. This method provides a linear history (with our fork's commits clearly on the top) but rewrites commit hashes of our fork's commits, which can disrupt collaborators.
2. Communicate with the team to avoid surprises.
3. main branch must be temporarily configured to accept force pushes (Settings -> Repository -> Protected Branches).
4. Overtime, as some changes get merged to upstream repo, we may opt for cherry-pick instead of cherry-pick, skipping our now obsolete commits.

### Method 2: Merge updates from original release tag
```
git checkout main
git checkout -b update-from-<release_tag>
git merge <release_tag>
git push origin update-from-<release_tag>
# Open an MR WITHOUT SQUASHING COMMITS!
```

**Important:** When creating the MR, **do NOT squash commits**.  
Squashing will rewrite history and cause numerous conflicts in subsequent updates.  
Keeping commits separate preserves the accurate history and makes future merges easier.

### Tag
After successfully updating the main branch, create a new tag: `<release_tag>.post0`

---

<p align="center">
  <img src="docs/readme/sqlmesh.png" alt="SQLMesh logo" width="50%" height="50%">
</p>
<p align="center">SQLMesh is a project of the <a href="https://www.linuxfoundation.org/">Linux Foundation</a>.</p>

SQLMesh is a next-generation data transformation framework designed to ship data quickly, efficiently, and without error. Data teams can run and deploy data transformations written in SQL or Python with visibility and control at any size.

It is more than just a [dbt alternative](https://tobikodata.com/reduce_costs_with_cron_and_partitions.html).

<p align="center">
  <img src="docs/readme/architecture_diagram.png" alt="Architecture Diagram" width="100%" height="100%">
</p>

## Core Features

<img src="https://github.com/SQLMesh/sqlmesh-public-assets/blob/main/vscode.gif?raw=true" alt="SQLMesh Plan Mode">

> Get instant SQL impact and context of your changes, both in the CLI and in the [SQLMesh VSCode Extension](https://sqlmesh.readthedocs.io/en/latest/guides/vscode/?h=vs+cod)

  <details>
  <summary><b>Virtual Data Environments</b></summary>

  * See a full diagram of how [Virtual Data Environments](https://whimsical.com/virtual-data-environments-MCT8ngSxFHict4wiL48ymz) work
  * [Watch this video to learn more](https://www.youtube.com/watch?v=weJH3eM0rzc)

  </details>

  * Create isolated development environments without data warehouse costs
  * Plan / Apply workflow like [Terraform](https://www.terraform.io/) to understand potential impact of changes
  * Easy to use [CI/CD bot](https://sqlmesh.readthedocs.io/en/stable/integrations/github/) for true blue-green deployments

<details>
<summary><b>Efficiency and Testing</b></summary>

Running this command will generate a unit test file in the `tests/` folder: `test_stg_payments.yaml`

Runs a live query to generate the expected output of the model

```bash
sqlmesh create_test tcloud_demo.stg_payments --query tcloud_demo.seed_raw_payments "select * from tcloud_demo.seed_raw_payments limit 5"

# run the unit test
sqlmesh test
```

```sql
MODEL (
  name tcloud_demo.stg_payments,
  cron '@daily',
  grain payment_id,
  audits (UNIQUE_VALUES(columns = (
      payment_id
  )), NOT_NULL(columns = (
      payment_id
  )))
);

SELECT
    id AS payment_id,
    order_id,
    payment_method,
    amount / 100 AS amount, /* `amount` is currently stored in cents, so we convert it to dollars */
    'new_column' AS new_column, /* non-breaking change example  */
FROM tcloud_demo.seed_raw_payments
```

```yaml
test_stg_payments:
model: tcloud_demo.stg_payments
inputs:
    tcloud_demo.seed_raw_payments:
      - id: 66
        order_id: 58
        payment_method: coupon
        amount: 1800
      - id: 27
        order_id: 24
        payment_method: coupon
        amount: 2600
      - id: 30
        order_id: 25
        payment_method: coupon
        amount: 1600
      - id: 109
        order_id: 95
        payment_method: coupon
        amount: 2400
      - id: 3
        order_id: 3
        payment_method: coupon
        amount: 100
outputs:
    query:
      - payment_id: 66
        order_id: 58
        payment_method: coupon
        amount: 18.0
        new_column: new_column
      - payment_id: 27
        order_id: 24
        payment_method: coupon
        amount: 26.0
        new_column: new_column
      - payment_id: 30
        order_id: 25
        payment_method: coupon
        amount: 16.0
        new_column: new_column
      - payment_id: 109
        order_id: 95
        payment_method: coupon
        amount: 24.0
        new_column: new_column
      - payment_id: 3
        order_id: 3
        payment_method: coupon
        amount: 1.0
        new_column: new_column
```
</details>

* Never build a table [more than once](https://tobikodata.com/simplicity-or-efficiency-how-dbt-makes-you-choose.html)
* Track what data’s been modified and run only the necessary transformations for [incremental models](https://tobikodata.com/correctly-loading-incremental-data-at-scale.html)
* Run [unit tests](https://tobikodata.com/we-need-even-greater-expectations.html) for free and configure automated audits
* Run [table diffs](https://sqlmesh.readthedocs.io/en/stable/examples/sqlmesh_cli_crash_course/?h=crash#run-data-diff-against-prod) between prod and dev based on tables/views impacted by a change

<details>
<summary><b>Level Up Your SQL</b></summary>
Write SQL in any dialect and SQLMesh will transpile it to your target SQL dialect on the fly before sending it to the warehouse.
<img src="https://github.com/SQLMesh/sqlmesh/blob/main/docs/readme/transpile_example.png?raw=true" alt="Transpile Example">
</details>

* Debug transformation errors *before* you run them in your warehouse in [10+ different SQL dialects](https://sqlmesh.readthedocs.io/en/stable/integrations/overview/#execution-engines)
* Definitions using [simply SQL](https://sqlmesh.readthedocs.io/en/stable/concepts/models/sql_models/#sql-based-definition) (no need for redundant and confusing `Jinja` + `YAML`)
* See impact of changes before you run them in your warehouse with column-level lineage

For more information, check out the [documentation](https://sqlmesh.readthedocs.io/en/stable/).

## Getting Started
Install SQLMesh through [pypi](https://pypi.org/project/sqlmesh/) by running:

```bash
mkdir sqlmesh-example
cd sqlmesh-example
python -m venv .venv
source .venv/bin/activate
pip install 'sqlmesh[lsp]' # install the sqlmesh package with extensions to work with VSCode
source .venv/bin/activate # reactivate the venv to ensure you're using the right installation
sqlmesh init # follow the prompts to get started (choose DuckDB)
```

</details>

> Note: You may need to run `python3` or `pip3` instead of `python` or `pip`, depending on your python installation.

<details>
<summary><b>Windows Installation</b></summary>

```bash
mkdir sqlmesh-example
cd sqlmesh-example
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install 'sqlmesh[lsp]' # install the sqlmesh package with extensions to work with VSCode
.\.venv\Scripts\Activate.ps1 # reactivate the venv to ensure you're using the right installation
sqlmesh init # follow the prompts to get started (choose DuckDB)
```
</details>


Follow the [quickstart guide](https://sqlmesh.readthedocs.io/en/stable/quickstart/cli/) to learn how to use SQLMesh. You already have a head start!

Follow the [crash course](https://sqlmesh.readthedocs.io/en/stable/examples/sqlmesh_cli_crash_course/) to learn the core movesets and use the easy to reference cheat sheet.

Follow this [example](https://sqlmesh.readthedocs.io/en/stable/examples/incremental_time_full_walkthrough/) to learn how to use SQLMesh in a full walkthrough.

## Join Our Community
Connect with us in the following ways:

* Join the [Tobiko Slack Community](https://tobikodata.com/slack) to ask questions, or just to say hi!
* File an issue on our [GitHub](https://github.com/SQLMesh/sqlmesh/issues/new)
* Send us an email at [hello@tobikodata.com](mailto:hello@tobikodata.com) with your questions or feedback
* Read our [blog](https://tobikodata.com/blog)

## Contributing
We welcome contributions! Please see [CONTRIBUTING.md](CONTRIBUTING.md) for guidelines on how to contribute, including our DCO sign-off requirement.

Please review our [Code of Conduct](CODE_OF_CONDUCT.md) and [Governance](GOVERNANCE.md) documents.

[Read more](https://sqlmesh.readthedocs.io/en/stable/development/) on how to set up your development environment.

## License
This project is licensed under the [Apache License 2.0](LICENSE). Documentation is licensed under [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).
