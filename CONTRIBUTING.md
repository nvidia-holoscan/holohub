# Contributing to HoloHub

Develop and publish your project in its owning repository, then register its
source in HoloHub so others can find it. HoloHub stores source locations;
project owners maintain the code, metadata, documentation, tests, and releases.

## Choose where to contribute

| Contribution | Where to develop it | Guide |
| --- | --- | --- |
| Application | [holoscan-applications](https://github.com/nvidia-holoscan/holoscan-applications/blob/main/CONTRIBUTING.md) or your own repository | [Applications](applications/README.md) |
| Reusable operators or components | The existing module's repository or a dedicated module repository | [Modules](modules/README.md) |
| Tutorial | [holoscan-tutorials](https://github.com/nvidia-holoscan/holoscan-tutorials/blob/main/CONTRIBUTING.md) or your own repository | [Tutorials](tutorials/README.md) |
| Benchmark or measurement tool | [holoscan-benchmarks](https://github.com/nvidia-holoscan/holoscan-benchmarks/blob/main/CONTRIBUTING.md) or your own repository | [Benchmarks](benchmarks/README.md) |
| Agent skill | The project it supports or a dedicated skill repository | [Skills](skills/README.md) |
| Registration, HoloHub documentation, or registry tooling | This repository | [Submit a pull request](#register-a-source) |

For an existing project, follow that repository's contribution guide. Keep
application-specific operators with the application; use a module when other
projects should reuse them as a dependency. SDK and CLI changes belong in
[holoscan-sdk](https://github.com/nvidia-holoscan/holoscan-sdk) and
[holoscan-cli](https://github.com/nvidia-holoscan/holoscan-cli), respectively.

## Prepare your source

Before requesting registration:

- Publish a publicly accessible source with a README, license, maintainer
  contact, and issue tracker or support route.
- Document the supported SDK and platforms, hardware, dependencies, data,
  setup commands, working directories, and expected results. Verify the
  workflow and keep tests in the source repository.
- Include `metadata.json` for applications, modules, tutorials, and benchmarks,
  following the [CLI metadata schemas](https://github.com/nvidia-holoscan/holoscan-cli/tree/main/src/holoscan_cli/metadata).
  Skills use `SKILL.md` instead; see the [skill guide](skills/README.md).
- Check the relevant category directory for an existing source. One record can
  cover a collection of projects or a module's operators. Add a project covered
  by an existing collection upstream; update the collection's `ref` here only
  if its registered revision needs to change.

## Request a registration change

The easiest path is the [registration request form](https://github.com/nvidia-holoscan/holohub/issues/new?template=registry.yml).
You need a GitHub account, but no local tools or JSON editing.

| Form field | What to enter |
| --- | --- |
| **Kind** | `application`, `module`, `tutorial`, `benchmark`, or `skill`. |
| **Name** | Lowercase letters, numbers, and single hyphens or underscores. Direct modules use their `holoscan-`-prefixed metadata name, with hyphens only; direct skills also allow hyphens only. See [discovery names](docs/registry-reference.md#discovery-names). A collection has its own name. |
| **Source URL** | An HTTPS Git repository URL, a hosted `metadata.json` / `SKILL.md` URL, or the directory serving that file. Required for new registrations. |
| **Git revision** | Prefer a full commit SHA; a branch or tag also works. A blank field uses the default branch for GitHub repository URLs or URLs ending in `.git`. For other Git URLs, including GitLab URLs without `.git`, enter a revision. Leave blank for hosted content. |
| **Repository path** | The project or collection directory within the Git repository; `.` means the root. Leave blank for hosted content. |
| **Issue tracker URL** | An HTTPS issue tracker or support form. If left blank for a new or moved GitHub/GitLab source with no tracker, automation tries its public issue tracker. |
| **Reason** | What the source provides or why the registration should change. |

To **update**, enter the existing Kind and Name and only the fields to change.
Blank fields keep their current values; `none` clears an optional value.
To **remove**, enter Kind and Name and tick Remove. Removal only deletes the
HoloHub record. To rename, remove the old registration first, then register the
new name after the removal merges.

Repository writers can trigger automation through issue changes. For community
requests, a maintainer runs the **Registry request** workflow with the issue
number and SHA256 of the reviewed body. Save and review the same snapshot before
approving it (replace `123` with the issue number):

```bash
gh api repos/nvidia-holoscan/holohub/issues/123 > registry-request.json
jq -r .body registry-request.json  # Review this saved body before continuing.
body_sha256=$(jq -j .body registry-request.json | sha256sum | cut -d ' ' -f 1)
gh workflow run registry-request.yml --repo nvidia-holoscan/holohub -f issue=123 -f body_sha256="$body_sha256"
```

Automation rejects a dispatch if the body no longer matches the reviewed hash,
and rejects issue-event snapshots superseded by another edit. Updates from `main`
refresh the existing proposal without accepting further issue edits. Automation comments on the
issue and opens or updates a pull request when the request is valid. Make
changes through the issue; closing it withdraws its open proposal,
and reopening allows it to be retried. A maintainer reviews and merges
the pull request, which closes the issue. **A merged record is a completed
registration.** Website publication is managed separately.

## Register a source

To submit JSON yourself instead of using the form:

1. Fork HoloHub, clone your fork, and create a branch from `main`.
2. Add or edit `<kind-directory>/<name>.json`. Start with a
   [fixture](tests/fixtures/) or a record in the relevant directory, replace
   its example values, and follow the [source record reference](docs/registry-reference.md).
3. Run the [validation checks](#validation) from your HoloHub checkout.
4. Sign off your commits with `git commit -s` and open a pull request against
   HoloHub's `main` branch. Include the source's
   purpose, maintainer, and validation results. Commit the registration only;
   project files stay upstream.

The same fork-and-pull-request workflow applies to HoloHub documentation and
tooling changes. For tooling changes, also run
`.venv/bin/python -m unittest discover -s tests -v`.

## Registry layout

| Kind | Record location |
| --- | --- |
| `application` | `applications/<name>.json` |
| `module` | `modules/<name>.json` |
| `tutorial` | `tutorials/<name>.json` |
| `benchmark` | `benchmarks/<name>.json` |
| `skill` | `skills/<name>.json` |

## Source records

Records require `name`, `kind`, and `source`, with an optional `issues_url`.
Git sources require a repository URL and `ref`, with an optional `path`.
Names match filenames and remain stable across releases. See the
[reference](docs/registry-reference.md) for a complete example, hosted sources,
identity rules, and validation details.

## Validation

Use Python 3.12–3.14 and Git 2.37 or newer. From the HoloHub repository root:

```bash
python3 -m venv .venv
.venv/bin/python -m pip install -r requirement.txt
.venv/bin/python utilities/validate_registry.py
.venv/bin/python utilities/validate_sources.py
```

The `pre-commit.ci` check runs local validation hooks on pull requests. To run the
same checks locally:

```bash
.venv/bin/python -m pip install pre-commit
.venv/bin/pre-commit run --all-files
```

Hooks check JSON and YAML syntax, Python correctness and stray debuggers,
file hygiene, and accidental private keys or files larger than 1 MiB.
Application code and datasets belong in the registered source repositories.
The registry hook installs its own pinned dependencies and runs on every commit,
checking the whole registry offline for invalid records, duplicate sources,
unexpected files, and symlinks. Unit tests and network-dependent source
validation run in the Registry CI workflow. To run hooks automatically when
committing, use `.venv/bin/pre-commit install`.

Python tooling, tests, and YAML configuration use NVIDIA copyright and
Apache-2.0 SPDX headers. Keep Python shebangs first and place the header below
them. JSON records and fixtures do not support comment headers.

The first validator checks record structure and duplicates offline. The second
requires network access: it fetches every registered source, validates its
descriptors, and checks CLI discovery (or skill frontmatter). Success means
both commands exit with no validation errors. Failures identify the record to
correct; see the [validation reference](docs/registry-reference.md#validation).

If a check fails on an unchanged registration, include the output in your pull
request or a [HoloHub issue](https://github.com/nvidia-holoscan/holohub/issues) so
maintainers can investigate. Identify which checks passed and which failed.

These checks require neither the Holoscan SDK nor a GPU, and do not build or
run projects. Project owners verify behavior and compatibility in their own
tests. `holoscan list` discovers projects in a local checkout; it does not
install them or submit a HoloHub registration.

## Signing Your Work



#### Signing Off Your Work

* We require that all contributors "sign-off" on their commits. This certifies that the contribution is your original work, or you have rights to submit it under the same license, or a compatible license.

  * Any contribution which contains commits that are not Signed-Off will not be accepted.

* To sign off on a commit you simply use the `--signoff` (or `-s`) option when committing your changes:
  ```bash
  $ git commit -s -m "Add cool feature."
  ```
  This will append the following to your commit message:
  ```
  Signed-off-by: Your Name <your@email.com>
  ```

* Full text of the DCO (https://developercertificate.org/):

  ```
    Developer Certificate of Origin
    Version 1.1

    Copyright (C) 2004, 2006 The Linux Foundation and its contributors.

    Everyone is permitted to copy and distribute verbatim copies of this
    license document, but changing it is not allowed.


    Developer's Certificate of Origin 1.1

    By making a contribution to this project, I certify that:

    (a) The contribution was created in whole or in part by me and I
        have the right to submit it under the open source license
        indicated in the file; or

    (b) The contribution is based upon previous work that, to the best
        of my knowledge, is covered under an appropriate open source
        license and I have the right under that license to submit that
        work with modifications, whether created in whole or in part
        by me, under the same open source license (unless I am
        permitted to submit under a different license), as indicated
        in the file; or

    (c) The contribution was provided directly to me by some other
        person who certified (a), (b) or (c) and I have not modified
        it.

    (d) I understand and agree that this project and the contribution
        are public and that a record of the contribution (including all
        personal information I submit with it, including my sign-off) is
        maintained indefinitely and may be redistributed consistent with
        this project or the open source license(s) involved.
  ```

Link to DCO: <https://developercertificate.org/>
