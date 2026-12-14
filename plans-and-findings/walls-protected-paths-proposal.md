# walls proposal: read-only protected paths in boxes

Proposal, 2026-12-08, written for the user (walls author). It replaces the
GitHub token proposal (`walls-github-token-proposal.md`, not needed for now)
as the one walls change the cluster plan would benefit from. Facts about
walls were read from the v0.3.2 source (file:line given). Facts about git
come from git's own documentation (git 2.55 on the Mac). Facts about Claude
Code come from its documentation (links given). Points not verified yet are
marked **to verify**.

## 1. The problem

walls limits what a box can read and write. Within the walled folder (and
any `mounts.rw` folder) a box can write anything, and that is intended. But
some files in a project folder are not just data: tools on the host run the
commands they name, or run them as code, when the user works in the folder
later. A box that writes such a file gets a command run on the host, with
the user's full rights, outside the wall.

The walls README already warns about files the box writes that the user
later runs (scripts, tasks), and the answer there is to review the changes.
That answer fails for the files below:

- **git's own files are not part of any diff or commit.** `.git/config`
  and `.git/hooks` can name commands that git runs during `git status`,
  `git commit` or `git push`. git's documentation, git(1) section SECURITY:
  "it is not safe to run Git commands in a .git directory (or the working
  tree that surrounds it) when that .git directory itself comes from an
  untrusted source. The commands in its config and hooks are executed in
  the usual way."
- **Editor and tool settings are usually ignored by git** (or nobody reads
  them in a diff), and editors act on them when the folder is opened.

Who writes in a box: the Claude session and, through the Slurm broker,
every job, which runs the project's code and its third-party packages. A
job box reuses the session box's Apptainer command (broker.py:1188, from
the template at :1313), so it has the same write access.

This is a boundary question for walls, not a general one: where Claude runs
unboxed (for example on a laptop), it already has the user's rights and
gains nothing by planting a hook. The planted file only matters because the
box is meant to stop at the folder. Claude Code's own sandbox handles the
same question the same way: its documentation lists "hooks and config
inside .git" among the paths that stay write-denied inside the working
directory, together with the `.claude` settings files, `.vscode`, `.idea`
and shell startup files ([sandboxing](https://code.claude.com/docs/en/sandboxing.md),
section "Protected paths"; the full list is in
[permission modes](https://code.claude.com/docs/en/permission-modes.md)).

## 2. Which paths, and why

Relative to each read-write mount (the walled folder and every
`mounts.rw` folder).

### git (required)

| Path | Why |
|---|---|
| `.git/config` | Names programs git runs: `core.fsmonitor` (on `git status`), `core.sshCommand` (on push or fetch over SSH), `core.pager`, `core.editor`, `credential.helper`, `alias.*` starting with `!`, `diff.*.textconv`, `filter.*.clean/smudge/process`, `merge.*.driver`, `gpg.program`, `core.hooksPath`, `include.path`. Every other way of making git run something has to be switched on here. |
| `.git/hooks` | Scripts git runs at fixed moments (pre-commit, post-checkout, pre-push, reference-transaction, ...). |
| the folder `core.hooksPath` points to, if inside the mount | Some projects keep hooks as tracked files (husky's `.husky/`, `.githooks/`). Then the hooks are ordinary files in the working tree, and protecting `.git/hooks` is not enough. walls reads the value on the host when the box starts (see §3.4). |
| `.git/modules/*/config`, `.git/modules/*/hooks` | The same, for submodules. |
| `.git` itself, as a mount point | So a box cannot rename `.git` away and put a new `.git` with its own config in its place (§3.2). |

Everything else in `.git` stays writable, or the session could not commit:
objects, refs, `index`, `HEAD`, logs, `packed-refs`, `FETCH_HEAD`,
`.git/worktrees/`, `info/exclude`. `.git/worktrees/*/config.worktree` is
only read when `extensions.worktreeConfig` is set in `.git/config`, which
is read-only, so it needs no protection of its own.

### Claude Code (recommended)

| Path | Why |
|---|---|
| `.claude/settings.json`, `.claude/settings.local.json` | Hooks (shell commands Claude Code runs on events) and permission rules. A box that adds a hook or an allow rule changes what the next Claude session runs, in a box or on the host. |
| `.claude/hooks/`, `.claude/commands/`, `.claude/agents/`, `.claude/skills/` | Code and instructions Claude Code loads. |
| `.mcp.json` (at the mount's root) | MCP servers are commands Claude Code starts. |

`.claude/worktrees/` must stay writable (Claude Code creates worktrees
there). `CLAUDE.md` is instructions, not code, and Claude edits it
legitimately; it is left writable (a changed `CLAUDE.md` is a prompt
injection route into the next session, which reviewing diffs does catch,
since it is tracked).

### Editors (recommended)

| Path | Why |
|---|---|
| `.vscode/` | `tasks.json` can run tasks when the folder opens (`runOn: folderOpen`), `settings.json` can point the editor at interpreters, terminals and tools in the folder, `launch.json` runs programs. VS Code's workspace trust limits some of this, but a folder the user trusted stays trusted when its settings change. |
| `.idea/` | Run configurations, external tools and file watchers (JetBrains IDEs). |

### direnv (recommended)

| Path | Why |
|---|---|
| `.envrc` | direnv runs it as shell code on `cd` into the folder. direnv only runs a file the user allowed, and a changed file needs a new `direnv allow`, but re-allowing is a habit. |

### Shell startup files (low priority)

| Path | Why |
|---|---|
| `.bashrc`, `.bash_profile`, `.bash_login`, `.bash_logout`, `.profile`, `.zshrc`, `.zprofile`, `.zshenv`, `.zlogin`, `.zlogout` | Shells read these from the home folder, not from the current folder, and walls refuses to wall the home folder (launch.py:182-186). So they only matter if a project script or the user sources them, or if the folder later becomes someone's home. Included because Claude Code's list includes them and the cost is low. |

### Others worth considering

From Claude Code's list: `.husky` (covered by the `core.hooksPath` rule
above), `.gitconfig` in the folder (git does not read it unless included,
and inclusion is set in the read-only `.git/config`), `.devcontainer`,
`.npmrc`, `.cargo`, `.yarn`, `.mvn`, `.claude.json`. Tracked build files
(`Makefile`, `pixi.toml` tasks, `pyproject.toml`) also name commands, but
they are tracked, so the README's advice (review the diff) works for them.

## 3. Design

### 3.1 Configuration

    protect.enabled = true                       (per folder, default on)
    protect.paths   = [ ...the list of §2... ]   (relative to each rw mount)

`protect.paths` is a list key that adds to the global list per folder, as
`mounts.ro` does; a folder can switch protection off with
`protect.enabled = false`. Changing either, like the Slurm limits, can only
be done on the host and takes effect at the next box start.

### 3.2 Mounts

walls already binds every mount in one sorted pass, parents before children
(launch.py:454-462: "parents are bound before children so that a nested
mount is not hidden by its parent's mount"). Protected paths join that set
with mode `ro`, as children of their rw mount, so they need no new
mechanism:

    --bind /home/kmt/phasic:/home/kmt/phasic:rw
    --bind /home/kmt/phasic/.git:/home/kmt/phasic/.git:rw
    --bind /home/kmt/phasic/.git/config:/home/kmt/phasic/.git/config:ro
    --bind /home/kmt/phasic/.git/hooks:/home/kmt/phasic/.git/hooks:ro
    --bind /home/kmt/phasic/.claude/settings.json:...:ro
    ...

- **`.git` is bound read-write onto itself** before its children. That
  makes it a mount point, and a mount point cannot be renamed or removed
  (EBUSY), so a box cannot move `.git` aside and create a new one with its
  own config. **To verify** under Apptainer with `--userns`: renaming a
  bind-mount point fails; renaming `.git/config`'s parent is refused.
- A file bound read-only cannot be replaced by renaming another file over
  it (rename onto a mount point fails), which covers editors and tools that
  write a temporary file and rename it. **To verify.**
- The same applies to `mounts.rw` folders that are git repositories.
- Job boxes inherit all of this, because they reuse the session box's
  command (broker.py:1188).

### 3.3 Paths that do not exist when the box starts

A bind needs its target to exist, and the target is in the user's folder on
the host. Three cases:

- **Always present:** `.git/config` and `.git/hooks` in a repository.
  Bound read-only.
- **Missing folders** (`.vscode/`, `.idea/`, `.claude/hooks/`, ...): walls
  creates an empty folder on the host and binds it read-only. git does not
  track empty folders, so nothing shows in `git status`; editors ignore an
  empty `.vscode/`. (walls already leaves empty folders behind as mount
  points, launch.py:228-236.)
- **Missing files** (`.envrc`, `.mcp.json`, `.claude/settings.local.json`,
  shell startup files): a placeholder file would show in `git status` and
  can change behaviour (an empty `.mcp.json` is invalid JSON for Claude
  Code; an empty `.envrc` makes direnv print "blocked"). So missing files
  are not bound; they are covered by detection (§3.5).

### 3.4 Reading `.git/config` safely: `core.hooksPath` and includes

Two settings in `.git/config` can move git's commands into ordinary files
of the working tree, where protecting `.git` alone would not reach them:

- `core.hooksPath` (hooks as tracked files, §2);
- `include.path` and `includeIf.*.path`: git reads the named file as part
  of the config. If that file is inside the rw mount, a box could add
  `core.fsmonitor` or any other setting to it while `.git/config` itself
  stays read-only.

walls reads both on the host before the box starts, without running git
in the folder: `git -C / config --file <mount>/.git/config --includes
--get-all include.path` (and the same for `includeIf` and
`core.hooksPath`). `-C /` keeps git from finding the folder's repository;
`--file` parses only that file; `--includes` is needed because includes
are off by default with `--file` (git-config(1)). Every resolved path
inside an rw mount joins the protected set, and a missing one is created
empty first (§3.3). Paths outside every rw mount cannot be written by a
box anyway.

### 3.5 Detection, for what mounts cannot cover

Mounts prevent changes to existing files. Two gaps remain:

1. protected files that did not exist at box start (§3.3) and are created
   in the box;
2. repositories created in the box: a box can make a new repository in any
   subfolder (`git init sub`), or rewrite a worktree's `.git` file
   (`gitdir: ...`) to point at a git folder it made. git run on the host
   inside that subfolder would use that repository's config.

Proposed:

- At box start, walls records a manifest of the protected set: for each
  protected path, whether it exists and a hash of its content; and every
  `.git` file or folder below the rw mounts (a bounded search, skipping
  `.git` internals and the usual large folders), with a hash of each `.git`
  file's content. The manifest lives in walls' ledger, which no box can
  write (launch.py:187-192).
- `walls check [--folder DIR]` on the host compares the folder with the
  last accepted manifest and lists every protected path that appeared or
  changed and every `.git` that is new or points elsewhere. It reads files
  only; it runs no git command in the folder.
- `walls trust [--folder DIR]` records the current state as accepted, after
  the user has looked.
- Box start (session and job) runs the check and warns. Jobs outlive the
  session, so the check that matters is the one the user runs on the host
  before using git or an editor in the folder.

Simplest rule for users, which the README can state: run git on the host
only at the top of the walled folder (whose `.git` is protected), not in
subfolders, unless `walls check` is clean.

## 4. What changes inside a box

Works as before: commits, branches, merges, rebases, `git worktree add`
(**to verify**: that it writes no `.git/config` in the cases a project uses;
it writes `.git/worktrees/<name>/`), fetch, tags, `git gc` (**to verify**:
that `gc` and `maintenance` do not rewrite `.git/config`; `maintenance
register` writes the global config, which is in the box home).

Fails, with git's own error: anything that changes repository settings, for
example `git config` without `--global`, `git remote add` or `set-url`,
`git push -u` and `git branch -u` (set an upstream), `git submodule add` or
`init`, `git lfs install`, hook installers such as `pre-commit install`. The
user does these on the host, before a session or between sessions.

Claude Code in the box: when the user picks "always allow" for a command,
Claude Code writes `.claude/settings.local.json`, which would fail.
**To verify:** that Claude Code reports this and carries on (the rule then
holds for the session only). Permission rules are set on the host instead.

## 5. What it does not cover

- Tracked files that name commands (`Makefile`, `pixi.toml` tasks,
  scripts): visible in diffs; the README's advice stays.
- What a box can read and send out: credentials in the box home, the
  folder's contents, and the open network. Outside walls' purpose.
- Bugs in git or editors when parsing files a box wrote (for example a
  crafted `.git/index`). Out of scope.
- A user who runs git on the host in a subfolder the box created, without
  `walls check` (§3.5).

## 6. Tests

On a compute node, in a box with Slurm access, and in a job box:

- Writing each protected path fails (`echo >> .git/config`, `rm
  .git/hooks/pre-commit.sample`, `mv .git .git-old`, `mv .git/config x`,
  writing `.vscode/settings.json`, writing `.claude/settings.json`).
- Writing elsewhere works (`.git/objects` via `git commit`, a new branch,
  a worktree under `.claude/worktrees/`, files in the working tree).
- The git operations of §4 that should work do; the ones that should fail
  fail with a clear error.
- With `core.hooksPath=.githooks` set on the host, `.githooks/` is
  read-only in the box.
- A missing `.envrc` created in the box is reported by `walls check` on the
  host; so are a new repository in a subfolder and a worktree `.git` file
  pointed elsewhere; `walls trust` clears the report.
- On the host after a session: `git status` and `git push` at the top of
  the walled folder run no command the box wrote (repeat the hostile-config
  test: try to plant `core.fsmonitor`, a `pre-push` hook and
  `core.sshCommand` from the box, and check that each attempt fails).
- With `include.path = ../myconfig` in `.git/config`, `myconfig` is
  read-only in the box.
- `protect.enabled = false` restores today's behaviour.

## 7. Effect on the phasic cluster plan

With this in walls and tested, the push clone of plan D-13 (Batch 0 step 2)
becomes optional: the user can push from the top of the walled clone on the
host after `walls check` is clean. Until then, the plan keeps the push
clone.
