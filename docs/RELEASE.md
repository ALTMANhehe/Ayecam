# Release Tag Reference

A reference guide to understanding the release tags used across this project's builds.

## Available Release Tags

| Tag | Platform | Build Type | Description |
|:---:|:---:|:---:|---|
| `WTB` | Windows | Test | Windows testing build. |
| `WCB` | Windows | Complete | Complete Windows build. |
| `LTB` | Linux | Test | Linux testing build. |
| `LCB` | Linux | Complete | Complete public Linux build. |

## Tag Breakdown
Each release tag consists of three characters.
| Character | Meaning |
|:---:|---|
| `W` | Windows |
| `L` | Linux |
| `T` | Test Build |
| `C` | Complete Build |
| `B` | Build |

> `Platform + Build Type + Build`
## Build Types

<details>
<summary><strong>Test Builds (WTB / LTB)</strong></summary>

- Primarily intended for testing and debugging.
- May contain incomplete features or known issues.
- Used to test changes before a complete release.

</details>

<details>
<summary><strong>Complete Builds (WCB / LCB)</strong></summary>

- Intended for general use.
- Contains the complete set of intended features for that release.
- May still receive bug fixes and updates.

</details>

---

> **Note:** Always check the individual release description for changes, compatibility information, and known issues.

