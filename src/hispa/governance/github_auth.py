"""Standalone Git helper embedded in Kaggle cells before the private clone exists."""


def git(secret, args, cwd=None):
    import base64
    import os
    import subprocess

    if not isinstance(secret, str) or not secret.strip():
        raise RuntimeError('Enable the GITHUB_TOKEN Kaggle Secret for this notebook.')
    token = secret.strip()
    if any(character.isspace() for character in token):
        raise RuntimeError('GITHUB_TOKEN contains embedded whitespace; save only the token value in Kaggle Secrets.')
    encoded = base64.b64encode(f'x-access-token:{token}'.encode()).decode()
    header = 'AUTHORIZATION: basic ' + encoded
    env = os.environ.copy()
    env['GIT_TERMINAL_PROMPT'] = '0'
    env['GCM_INTERACTIVE'] = 'Never'
    for name in tuple(env):
        if name.startswith('GIT_TRACE') or name == 'GIT_CURL_VERBOSE':
            env.pop(name, None)
    command = ['git', '-c', 'credential.helper=', '-c', 'http.extraHeader=',
               '-c', f'http.https://github.com/.extraHeader={header}']

    def run(arguments, preflight=False):
        try:
            result = subprocess.run(command + arguments, cwd=cwd, env=env,
                                    text=True, capture_output=True, timeout=300)
        except subprocess.TimeoutExpired:
            raise RuntimeError('GitHub access timed out. Check Kaggle Internet and retry this bootstrap cell; no science was started by this cell.') from None
        if result.returncode:
            message = result.stderr or result.stdout or 'Git returned no diagnostic.'
            for value in (header, encoded, secret, token):
                message = message.replace(value, '[REDACTED]')
            guidance = ('GitHub repository access preflight failed. ' if preflight else 'Git operation failed. ')
            guidance += ('Check Kaggle Internet and that the enabled GITHUB_TOKEN is an unexpired GitHub personal access token authorized for rana-m-ahmed/'
                         'Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers. '
                         'A fine-grained token must select that resource owner and repository with Contents: Read for cloning, '
                         'or Contents: Read and write for evidence delivery. A classic token needs repo scope; '
                         'use classic if your account is a repository collaborator and cannot select rana-m-ahmed as resource owner. '
                         'Save the token value in Kaggle Secrets; never paste it into notebook code or chat. ')
            raise RuntimeError(guidance + '\nSanitized Git diagnostic: ' + message[-1500:].strip())
        return result.stdout.rstrip()

    try:
        if args and args[0] == 'clone':
            # Check the fixed repository and requested main ref before creating a clone.
            repository = 'https://github.com/rana-m-ahmed/Research-Work-Adversarial-Amnesia-Hidden-State-Poisoning-in-Mamba-Based-Robotic-Controllers.git'
            run(['ls-remote', '--exit-code', repository, 'refs/heads/main'], preflight=True)
        return run(args)
    finally:
        token = encoded = header = secret = None
