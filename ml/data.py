"""Reproducible, entirely fictional Microsoft 365 support tickets.

A label is the intended first routing destination in this simulation. It does
not establish a root cause. Each symptom template belongs to exactly one split.
Generic context, product names and the telemetry model are shared by design.
"""

from random import Random

LABELS = ("Identity", "Messaging", "Endpoint", "Collaboration", "Network")

# All five values are percentages. Positions correspond to LABELS.
METRICS = (
    "failed sign-ins",
    "delayed mail",
    "noncompliant devices",
    "failed file syncs",
    "packet loss",
)
_BASE = (2, 1, 4, 2, 0.5)
_SPIKE = (25, 22, 30, 23, 9)

# Reserve whole symptom families before rendering any tickets. No randomly
# generated paraphrase of a training template goes into a holdout partition.
_SYMPTOMS = {
    "Identity": {
        "train": (
            "{app} asks me to sign in again after every MFA approval.",
            "I changed my password and now I cannot sign in to {app}.",
            "My new phone never receives the Authenticator prompt.",
            "I get an access denied page right after signing in to {app}.",
            "The password reset link sends me back to the login screen.",
            "{app} keeps asking me to verify my account.",
            "My account locks as soon as I try to log in.",
            "I approve the sign-in on my phone but the browser keeps waiting.",
            "Single sign-on opens a blank login page when I launch {app}.",
            "I cannot register my new phone for MFA.",
            "The verification code expires before I can enter it.",
            "{app} says my session expired even after a fresh sign-in.",
            "A conditional access message blocks me from {app}.",
            "I get a password prompt each time I switch between Office apps.",
            "The sign-in page keeps selecting an old account.",
            "The security key is missing from my sign-in options.",
            "I can open my inbox but {app} redirects me to login.",
            "The Authenticator number on my screen does not match my phone.",
        ),
        "calibration": (
            "I never get past the password screen when opening {app}.",
            "Signing in sends the approval request to a phone I no longer have.",
            "The login page for {app} keeps refreshing after I enter my code.",
            "My account gets locked before I can approve the MFA prompt.",
            "My browser forgets the session for {app} after a few minutes.",
            "I cannot get a verification code to finish my password reset.",
        ),
        "test": (
            "I approved the MFA request twice and {app} still wants another one.",
            "I can sign in on the web but {app} says my password is wrong.",
            "The reset worked but my account is still locked.",
            "Opening {app} takes me straight back to the sign-in form.",
            "I switched phones and Authenticator no longer shows my work account.",
            "My laptop is online but I cannot get past verification in {app}.",
        ),
    },
    "Messaging": {
        "train": (
            "Messages to {recipient} are stuck in my Outlook outbox.",
            "Mail sent to the shared mailbox arrives hours late.",
            "I get a delivery failure when I email {recipient}.",
            "Our distribution list stopped forwarding messages to new members.",
            "Outlook shows the email in Sent but the recipient never gets it.",
            "I cannot send as the shared mailbox anymore.",
            "Meeting invitations are missing from my Outlook calendar.",
            "Replies from {recipient} land in junk mail.",
            "My incoming messages have been delayed by over an hour.",
            "The scanner says sent but nothing shows up in my inbox.",
            "Messages with attachments bounce back from {recipient}.",
            "Outlook says my mailbox is full even after I cleared space.",
            "The shared inbox is missing from the Outlook folder list.",
            "I cannot open the encrypted email from {recipient}.",
            "The transport rule seems to be rejecting outbound mail.",
            "A calendar invite shows as delivered but nobody got the meeting link.",
            "Email from {recipient} is being held in quarantine.",
            "The automatic replies from our shared mailbox never reach senders.",
        ),
        "calibration": (
            "Incoming mail is visible on the web long before it appears in Outlook.",
            "A message to {recipient} comes back as undeliverable.",
            "My inbox has no new messages even though multiple people emailed me.",
            "The shared mailbox opens but refuses to send replies.",
            "Calendar updates from {recipient} keep arriving late.",
            "The whole distribution list missed an email with a PDF attached.",
        ),
        "test": (
            "I sent a test email to {recipient} and it sat in the outbox for an hour.",
            "Outlook opens fine but yesterday's mail is only arriving now.",
            "Replies from our shared inbox are going out under my own name.",
            "Every message from {recipient} gets flagged as spam.",
            "The meeting is in Teams but the invite never made it to my inbox.",
            "Delivery to {recipient} fails only when I attach a file.",
        ),
    },
    "Endpoint": {
        "train": (
            "Intune still shows my {device} as noncompliant after the update.",
            "The Company Portal cannot finish enrolling my {device}.",
            "My laptop is stuck on the Autopilot setup screen.",
            "The required apps never install on our new Windows devices.",
            "My {device} is missing from the list of managed devices.",
            "Outlook says this device must be compliant before I can open mail.",
            "The latest Windows update fails on every restart.",
            "My {device} has not checked in with Intune since setup.",
            "The Company Portal says device registration is incomplete.",
            "The encryption policy never reaches my new laptop.",
            "Teams wants a managed device even though my {device} is enrolled.",
            "I cannot install {app} through the Company Portal.",
            "The compliance check reports an old OS version on my {device}.",
            "The work profile disappears from my phone after enrollment.",
            "My Windows laptop prompts for a recovery key at every boot.",
            "Intune reports pending installation for {app} on my laptop.",
            "The device setup assistant never gets past app installation.",
            "My {device} needs a security update but the install button is missing.",
        ),
        "calibration": (
            "I enrolled my {device} yesterday and Intune still marks it as personal.",
            "A required app keeps reinstalling after the Windows update.",
            "My work phone fails its compliance check in Company Portal.",
            "Autopilot hangs while preparing the laptop for work.",
            "{app} opens in the browser but will not install on my managed laptop.",
            "The profile for my {device} shows a stale check-in time.",
        ),
        "test": (
            "My {device} passes the local checks but Intune says it is out of compliance.",
            "Device enrollment stops when Company Portal tries to add the work profile.",
            "Outlook refuses to load until I register this laptop as a managed device.",
            "The new laptop gets stuck fetching required apps during Autopilot.",
            "My {device} keeps restarting instead of completing the OS update.",
            "I can sign in to {app} but the installation is still pending in Intune.",
        ),
    },
    "Collaboration": {
        "train": (
            "OneDrive stopped syncing the shared {file}.",
            "My edits to the {file} never appear in the Teams channel.",
            "SharePoint gives me access denied on a shared folder.",
            "Two copies of the {file} appeared after a sync conflict.",
            "The OneDrive icon shows pending changes all day.",
            "I can open a Teams chat but its Files tab is empty.",
            "The sharing link for the {file} no longer opens.",
            "I cannot upload the {file} to our SharePoint library.",
            "My colleague saved the {file} but I only see an older version.",
            "The Teams recording is missing from our channel folder.",
            "OneDrive says there is no space to sync a small file.",
            "The document library opens in SharePoint but the local folder is empty.",
            "I lost edit permission on the {file} after it was moved.",
            "The file is locked for editing even though everyone closed it.",
            "I cannot add a guest to our Teams channel.",
            "SharePoint search cannot find the new {file}.",
            "The {file} opens read-only when we try to edit it together.",
            "OneDrive uploads keep failing but my email works.",
        ),
        "calibration": (
            "Changes made to the {file} in Teams do not sync to my desktop.",
            "The SharePoint folder is visible but I cannot add documents.",
            "OneDrive makes a new copy of the {file} whenever I save it.",
            "A link from Outlook opens the wrong version of a shared file.",
            "Guests cannot open the library in our Teams channel.",
            "SharePoint stopped letting us edit the {file} at the same time.",
        ),
        "test": (
            "My local {file} is a day behind the copy on SharePoint.",
            "The sync arrows in OneDrive never go away after I save a file.",
            "The link works for me but the team gets a permission error on the {file}.",
            "Uploading to the Teams folder fails even for a tiny document.",
            "I can join the meeting but cannot open the shared recording.",
            "We edited the same {file} and now OneDrive shows conflicting versions.",
        ),
    },
    "Network": {
        "train": (
            "Teams calls keep dropping when I am on {connection}.",
            "I can sign in but every Office app times out on {connection}.",
            "Audio cuts out in Teams whenever I turn on the camera.",
            "The VPN disconnects as soon as a large download starts.",
            "We are seeing packet loss and high latency on {connection}.",
            "Outlook and Teams both go offline on {connection}.",
            "The browser cannot resolve the SharePoint address on {connection}.",
            "My laptop keeps losing Wi-Fi in the meeting room.",
            "File uploads are slow across several sites on {connection}.",
            "Remote desktop freezes whenever I join a video meeting.",
            "Teams shows poor connection quality on every call.",
            "My VPN connects but internal sites are unreachable.",
            "The video feed stalls and then catches up a few seconds later.",
            "OneDrive disconnects on {connection} but works on my hotspot.",
            "DNS lookups are timing out for multiple Microsoft sites.",
            "Everyone on this floor has a slow connection to {app}.",
            "There is a long delay between speaking and hearing replies in Teams.",
            "The same {app} page loads on mobile data but times out on Wi-Fi.",
        ),
        "calibration": (
            "Teams audio sounds choppy on {connection} until I disable video.",
            "My remote session drops every few minutes over the VPN.",
            "SharePoint and Outlook are both slow when I use {connection}.",
            "The Wi-Fi signal looks fine but calls keep freezing.",
            "We measured a spike in packet loss during the meeting.",
            "{app} is unreachable on {connection} but works from home.",
        ),
        "test": (
            "People on my Teams call say my voice breaks up on {connection}.",
            "My VPN drops halfway through copying files from the office.",
            "Every site takes ages to load on {connection} and Outlook goes offline.",
            "Video freezes during meetings but switching to a hotspot fixes it.",
            "I lose the connection to {app} as soon as I join the office Wi-Fi.",
            "DNS is slow and several Office apps time out at once.",
        ),
    },
}

_SLOTS = {
    "app": ("Outlook", "OneDrive", "Teams", "Microsoft 365", "Excel", "Word"),
    "device": ("tablet", "laptop", "phone", "Windows device", "work device"),
    "recipient": ("a vendor", "the project team", "a partner", "a client", "the help desk"),
    "file": ("workbook", "presentation", "spreadsheet", "document", "project plan"),
    "connection": ("the office Wi-Fi", "the VPN", "the guest Wi-Fi", "the wired connection"),
}

# Sample without replacement within each template to prevent duplicate text.
_CONTEXT = (
    "It worked yesterday.",
    "This started before lunch.",
    "I first noticed it on Monday.",
    "It happened again this afternoon.",
    "It worked fine last week.",
    "Has anyone else reported this?",
    "It started after the weekend.",
    "I tried again a few minutes later with the same result.",
    "It happens every time I try.",
    "This has been happening for two days.",
    "It started during the morning shift.",
    "Can you take a look today?",
    "It worked earlier today.",
    "I have tried three times.",
    "I reported this last week and it is back.",
    "This is holding up our monthly close.",
    "We need this for a client meeting.",
    "I can show you what happens.",
    "It first happened on Friday.",
    "I still have the same problem today.",
)


def _metrics(rng, queue):
    """Simulate a noisy snapshot of percentages, ordered as in METRICS."""
    # One incident can be visible on multiple dashboards. Sometimes its
    # symptoms are local while an unrelated service is having a bad day.
    values = [base * rng.lognormvariate(0, 0.52) for base in _BASE]
    other = (queue + rng.randrange(1, len(LABELS))) % len(LABELS)
    mode = rng.random()
    if mode < 0.10:  # unrelated spike dominates
        values[other] += _SPIKE[other] * rng.uniform(0.5, 1.2)
    elif mode < 0.20:  # quiet service dashboards for a local problem
        values[queue] += _SPIKE[queue] * rng.uniform(0, 0.12)
    else:
        values[queue] += _SPIKE[queue] * rng.uniform(0.2, 1.3)
        if mode < 0.38:  # a second service also shows degraded performance
            values[other] += _SPIKE[other] * rng.uniform(0.2, 1.0)
    return [round(min(100.0, value), 2) for value in values]


def generate(seed=41):
    """Return 900 training, 300 calibration and 300 test tickets in split order."""
    rng = Random(seed)
    records = []
    for split in ("train", "calibration", "test"):
        batch = []
        for queue, label in enumerate(LABELS):
            for template in _SYMPTOMS[label][split]:
                # Include a short ticket without context for every symptom.
                for context in ["", *rng.sample(_CONTEXT, 9)]:
                    slots = {key: rng.choice(options) for key, options in _SLOTS.items()}
                    symptom = template.format(**slots)
                    batch.append({
                        "split": split,
                        "text": (symptom + " " + context).rstrip(),
                        "metrics": _metrics(rng, queue),
                        "label": label,
                    })
        rng.shuffle(batch)
        for ticket in batch:
            records.append({"id": f"INC-{len(records) + 1:04d}", **ticket})
    return records
