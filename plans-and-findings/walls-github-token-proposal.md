# GitHub access from walls boxes: requirements and a proposed walls feature

**Status 2026-12-08: not needed for now.** The cluster plan keeps no GitHub
credential in any box (decision D-13 in
`plans-and-findings/cluster-dev-environment-plan.md`): the session fetches
the public repository anonymously and the user pushes from the host. Two
findings after this proposal was written led there, and they also weaken
the feature below:
- Job boxes can write the box home and the walled folder (a job box reuses
  the session box's Apptainer command, walls broker.py:1188 and :1313,
  with the read-write box home mount, launch.py:393). Code in a job can
  therefore change programs, hooks and scripts that the session runs
  later, so keeping the token out of job boxes (§4) does not keep it from
  a job that targets it.
- A token with Contents write can push a `v*` tag, which starts phasic's
  PyPI and conda release workflows; they have no approval step.
Kept for reference, in case GitHub access from boxes is wanted later.

Proposal, 2026-12-08, written for the user (walls author). It describes what
a Claude session in a walls box needs to work with GitHub, why the
straightforward setup is unsafe once more than one project uses walls, and a
suggested walls feature that makes the setup one command and hard to get
wrong. Facts about walls were read from the v0.3.2 source (file:line given);
facts about GitHub come from GitHub's documentation (links given). Points
that are not verified yet are marked **to verify**.

Labels used below:
- **a box**: a walls Apptainer container; only its walled folder is writable.
- **the box home**: `~/.walls/home` on the host, mounted as `/home/$USER`
  inside every box (launch.py:321, :393).
- **a job box**: the box a job submitted through walls' `sbatch` broker
  runs in (broker.py:1228 `job_run`).
- **the token**: a GitHub fine-grained personal access token.

## 1. What a session needs from GitHub

For the phasic work (cluster plan, branch `plan/cluster-gate`):

| Need | GitHub permission (fine-grained token) |
|---|---|
| fetch and push branches (never master, by rule) | Contents: read and write |
| start CI runs (`gh workflow run`), read runs, logs, artifacts | Actions: read and write |
| (added by GitHub on every token) | Metadata: read |

Nothing else. In particular **not Workflows**: it is only needed to push
commits that change `.github/workflows/`, and without it GitHub refuses such
a push, which is a useful guard. Other projects may need other permissions
(for example Pull requests: write), so the permission set must be a
parameter.

A fine-grained token is limited to chosen repositories of one owner, but not
to branches. "Never push master" therefore remains a rule of conduct; a
repository ruleset on master (block pushes and deletion, owner as bypass
actor) is the technical guard if one is wanted.

## 2. Facts that shape the design

### GitHub

- **Fine-grained tokens cannot be created through the API or `gh`.** The
  REST API only lets organization owners list, approve and revoke them.
  Creation is in the web UI only.
- **Template URLs** (since 2025-08-26, [changelog](https://github.blog/changelog/2025-08-26-template-urls-for-fine-grained-pats-and-updated-permissions-ui),
  [docs](https://docs.github.com/en/authentication/keeping-your-account-and-data-secure/managing-your-personal-access-tokens),
  section "Pre-filling fine-grained personal access token details using URL
  parameters"): `https://github.com/settings/personal-access-tokens/new`
  takes `name` (at most 40 characters), `description` (at most 1024),
  `target_name` (the owner: user or organization), `expires_in` (1-366 or
  `none`; default 30) and one parameter per permission, such as
  `contents=write&actions=write`. **There is no parameter for choosing
  repositories:** the user must still pick "Only select repositories" and
  the repository by hand. This is the one step a tool cannot fill in, and
  the one a check must catch.
- Fine-grained tokens start with `github_pat_`; classic tokens with `ghp_`.
- An organization can require owner approval of fine-grained tokens; until
  then API calls with the token fail.
- **To verify:** that the response header
  `github-authentication-token-expiration` gives a fine-grained token's
  expiry (it does for classic tokens), and that `GET /user/repos` with a
  fine-grained token lists exactly the repositories the token was given.
  Both are used by the checks in §4.

### walls 0.3.2

- **The box home is shared by every box of the user** (config.py
  `paths.home`, global only, config.py `GLOBAL_ONLY_KEYS`). Anything stored
  there, such as `gh`'s login in `~/.config/gh/hosts.yml`, is readable by
  every box of every project, and a second project's `gh auth login`
  replaces the first one's.
- **Job boxes see everything the session box sees**: a job runs with the
  session box's mounts (broker.py:17, `job_run`), and with the submitting
  shell's exported environment minus `SLURM_*`, `SBATCH_*`, `SLURMD_*`,
  `WALLS_*`, `TMPDIR` and some shell variables (slurm.py:692-696). Jobs run
  the project's tests and third-party packages, which do not need GitHub.
- **walls has no per-folder environment setting**; `shell.env_pass` only
  passes host variables through (config.py `shell.env_pass`).
- **Programs from the host:** the box's `PATH` starts with the box home's
  `.local/bin` (launch.py:396). Host `PATH` folders are mounted
  (`path.mount_host_path`, default true), but not ones under the user's
  home (launch.py:345 `never_prefix`) or under `/usr` (`path.exclude`). So
  a `gh` installed with conda or pixi in the home folder, or in
  `/usr/bin`, is not visible in a box; one copied into the box home's
  `.local/bin` is. `gh` is a single static binary and holds no secret, so
  sharing it through the box home is fine.
- Job environments are stored in plain text for 14 days
  (`slurm.keep_days`), so a token must never be in an environment
  variable; a path to a file is fine.

## 3. The problem with the plain setup

The plain setup (install `gh` in the box home, `gh auth login` there, `gh
auth setup-git`) works for one project but:

1. every box of every project can read the token;
2. every job box can read it, so every test and every third-party package
   run in a job can;
3. a second project's login silently replaces the first;
4. nothing checks that the token is fine-grained, limited to the intended
   repository, or still valid; choosing "All repositories" by mistake, or
   pasting a classic token, goes unnoticed;
5. the session can overwrite or delete the login.

## 4. Proposed walls feature

### Commands (sketch)

    walls gh login  OWNER/REPO [--folder DIR] [--perm NAME=LEVEL ...]
                    [--expires DAYS] [--jobs]
    walls gh status [--folder DIR]
    walls gh logout [--folder DIR]

Run on the host, not in a box (refuse inside a box, as the other host-side
commands should). `--folder` defaults to the current folder, as for `walls
config`. Default permissions `contents=write actions=write`; default expiry
90 days.

### `walls gh login`

1. **Print the template URL** (and open it if a browser is available):
   `name` = `walls <folder name> <host>` cut to 40 characters, `description`
   naming the folder and host (so the token list on GitHub says where each
   token lives), `target_name` = OWNER, `expires_in`, and the permissions.
   Print the one manual step: "Repository access: Only select repositories,
   then REPO".
2. **Read the token** from the terminal without echo (never from an
   argument or environment variable, so it is not in shell history or a
   process list).
3. **Check it, and store nothing if any check fails:**
   - it starts with `github_pat_` (refuses classic tokens);
   - `GET /repos/OWNER/REPO` succeeds and `permissions.push` is true (the
     repository was selected; a pending organization approval shows up
     here as a failure, with that hint in the message);
   - the token reaches no other private repository: `GET /user/repos`
     lists only OWNER/REPO (**to verify**, §2); this catches "All
     repositories";
   - record the expiry from the response header if present (**to verify**).
4. **Store it per folder, outside the box home:**
   `~/.walls/credentials/<folder-key>/gh/hosts.yml`, folder 0700, file 0600,
   in `gh`'s own format (what `GH_CONFIG_DIR=<that folder> gh auth login
   --with-token --git-protocol https --insecure-storage` writes; walls can
   run `gh` for this or write the file itself). `<folder-key>` is whatever
   walls already uses to key per-folder state (the `~/.walls/work`
   `<folder>-<hash>` naming). Also record OWNER/REPO, the permissions and
   the expiry beside it.
5. If `gh` is not in the box home's `.local/bin`, offer to copy the host's
   `gh` there (`cp -L` of `command -v gh`), or to download a release.

### At box start (session boxes of that folder only)

- Bind the folder's credential folder **read-only** at a fixed path, for
  example `/walls/credentials/gh`, and set `GH_CONFIG_DIR` to it. Set
  `GH_NO_UPDATE_NOTIFIER=1` (and check that `gh` works with a read-only
  config folder; **to verify**: `gh` may want to write `state.yml`; if so,
  give it a writable `GH_CONFIG_DIR` in the box's `/tmp` that holds a copy
  of `config.yml` and a symlink to the read-only `hosts.yml`).
- Make `git push` use it without editing any file, through git's
  environment configuration (git 2.31 or later):

      GIT_CONFIG_COUNT=2
      GIT_CONFIG_KEY_0=credential.https://github.com.helper
      GIT_CONFIG_VALUE_0=            (empty: clears inherited helpers)
      GIT_CONFIG_KEY_1=credential.https://github.com.helper
      GIT_CONFIG_VALUE_1=!gh auth git-credential

  No `gh auth setup-git`, so nothing is written to the box home's
  `.gitconfig` and other projects' boxes are unaffected.
- Warn at start if the token expires within 7 days, or has expired.
- If no login exists for the folder, set nothing (the box behaves as now).

### Job boxes

- **By default, job boxes get neither the mount nor the variables** (drop
  `GH_CONFIG_DIR` and `GIT_CONFIG_*` in `job_environment`, slurm.py, and
  leave the credential mount out of the job's mount set). Jobs run tests
  and third-party code and do not need GitHub. `walls gh login --jobs`
  (or a config key such as `gh.jobs = true`) opts in for projects that
  do.
- This closes point 2 of §3 for the GitHub token. The Claude Code login in
  the box home stays readable by job boxes; that is a separate question
  (the same per-folder mechanism could later apply to it).

### `walls gh status` and `walls gh logout`

- `status`: repository, permissions, expiry and days left, and a live
  check (`GET /repos/OWNER/REPO`) that the token still works.
- `logout`: delete the folder's credential folder and print the GitHub
  page to revoke the token (`https://github.com/settings/personal-access-tokens`).
  **To verify:** whether GitHub's credential revocation endpoint
  (`POST /credentials/revoke`, 2025) accepts fine-grained tokens, in which
  case `logout` can revoke it too.

### What this gives, against §3

| §3 point | With the feature |
|---|---|
| 1. every project's boxes read the token | only boxes of the folder it was made for |
| 2. every job box reads it | job boxes do not, unless opted in |
| 3. a second project replaces the first | one login per folder |
| 4. wrong token unnoticed | classic token, wrong or extra repositories, failed approval: refused before storing; expiry warned |
| 5. session can change the login | mounted read-only; changed only on the host |

What it does not change: a session box can still read its own token (it
must, to push), and the token's own limits (§1) are the boundary.

## 5. Without a walls change (fallback)

If the feature is not built, the same per-folder separation can be had by
hand, at the cost of the read-only mount and the job-box exclusion:

1. Create the token from the template URL, for phasic:
   `https://github.com/settings/personal-access-tokens/new?name=walls+phasic+cluster&description=Push+non-master+branches+and+start+CI+from+walls+boxes&target_name=munch-group&expires_in=90&contents=write&actions=write`
   and choose Only select repositories, then phasic.
2. Copy `gh` into `~/.walls/home/.local/bin/` (see §2: a `gh` under the
   home folder or `/usr` is not visible in a box).
3. On the host, store the login inside the clone's `.git` folder (git
   never commits anything there; worktrees share it):

       GH_CONFIG_DIR=/home/kmt/phasic/.git/gh gh auth login --with-token --git-protocol https --insecure-storage

   (paste the token, Enter, Ctrl-D).
4. In the clone, make git use it:

       git -C /home/kmt/phasic config credential.https://github.com.helper ''
       git -C /home/kmt/phasic config --add credential.https://github.com.helper '!GH_CONFIG_DIR=/home/kmt/phasic/.git/gh gh auth git-credential'

5. In the clone's `.claude/settings.local.json`, add
   `"env": {"GH_CONFIG_DIR": "/home/kmt/phasic/.git/gh"}` so `gh` commands
   in the Claude session use it.
6. Make sure the clone's remote is `https://github.com/...` (SSH keys are
   not in the box home): `git -C /home/kmt/phasic remote -v`.

Side effect of step 4: `git push` on the host inside that clone can also
use the token (after the user's own credential helpers). Job boxes of the
folder can read the token.

## 6. Tests for the feature

- `login` refuses: a classic token; a token for another repository; a token
  with "All repositories"; a token pending organization approval; an
  expired token. Nothing is stored after a refusal.
- A box of the folder: `gh auth status` shows the token; `git push` of a
  test branch works; writing to `$GH_CONFIG_DIR` fails (read-only).
- A box of another folder: no `GH_CONFIG_DIR`, no mount, `git push` asks
  for credentials.
- A job box of the folder: no `GH_CONFIG_DIR`, no mount, no `GIT_CONFIG_*`
  (and with `--jobs`: all three present).
- `walls gh status` reports the expiry; box start warns within 7 days.
- `logout` removes the store; the next box start sets nothing.
- No token text in: the job records (`slurm.keep_days` files), the box
  environment, the process list during `login`.
