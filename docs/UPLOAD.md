# Upload this folder to GitHub

Upload this folder, not the parent working directory. It contains code, report, selected results, and dependency files; no private keys or model checkpoints are included.

1. Create a new, empty GitHub repository, for example `harborlight-support`. Do not add a GitHub-generated README, license, or .gitignore; this folder already supplies the README and ignore rules.
2. Open Terminal in this folder and run:

```sh
git init -b main
git add .
git status --short
git commit -m "Add project code and results"
```

3. Use the HTTPS URL GitHub shows for your new repository:

```sh
git remote add origin https://github.com/YOUR_USERNAME/harborlight-support.git
git push -u origin main
```

Replace `YOUR_USERNAME` and the repository name with your actual GitHub URL. GitHub may ask you to sign in. Repository creation, authentication, and pushing are left to the owner; no remote repository was created by preparing this folder.

Share the repository link with your professors. For a private repository, invite their GitHub accounts as collaborators. For a public repository, anyone with the link can read it. No file in the prepared folder requires Git LFS.
