globalThis.SCENARIOS = [
  { name: 'Sign-in loop', text: 'Outlook keeps asking me to sign in. I approve the MFA prompt on my phone, but the login screen comes right back.', metrics: [21, 1.4, 4.3, 2, .4] },
  { name: 'Mail delay', text: 'Outlook says sent, but customers are getting our emails two hours later.', metrics: [1.8, 25, 4.1, 1, .3] },
  { name: 'New laptop', text: 'The new laptop is still showing as noncompliant in Company Portal after enrollment.', metrics: [3, 1, 29, 1.5, .5] },
  { name: 'Stale files', text: 'I edited the document on my laptop, but the SharePoint folder still shows the old version.', metrics: [1.3, .7, 4, 24, .3] },
  { name: 'Dropped calls', text: 'I can sign in to Teams, but the audio keeps dropping during every call on the office Wi-Fi.', metrics: [1.6, 1.3, 4, 2, 8] },
  { name: 'Mixed signals', text: 'I cannot open Outlook or Teams this morning.', metrics: [10, 8, 4, 2, 4] }
];
