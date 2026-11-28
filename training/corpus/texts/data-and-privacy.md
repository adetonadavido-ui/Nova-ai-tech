# Data and Privacy Principles

Data is a recorded representation of facts, observations, events, or ideas. A dataset is a collection of related records prepared for a purpose. Before collecting data, a project should explain why it needs the information, what will be collected, who can access it, how long it will be kept, and how deletion requests will be handled.

Personal data can identify a person directly or indirectly. Examples include a name, contact details, precise location, account identifiers, and combinations of attributes that make a person recognisable. Sensitive information deserves stronger protection. A project should avoid collecting personal information when a non-personal example can teach the same concept.

Data minimisation means collecting only what is necessary. Purpose limitation means using information only for purposes that were explained and authorised. Access control means giving each account only the permissions needed for its work. Encryption can protect stored data and data sent across networks. Backups help recovery, but backups also need protection and a retention policy.

A machine learning dataset needs a documented source and a clear rights basis. The project should record whether content was created by the team, licensed for the intended use, or supplied with permission. A public webpage is not automatically free training data. A downloadable file does not establish copyright permission. If rights are uncertain, exclude the material until the question is resolved.

Quality review should look for errors, duplicates, outdated facts, hidden personal information, malicious instructions, and content outside the intended scope. A manifest can record each document path, source, licence, approval status, and cryptographic checksum. A checksum helps detect whether a file changed; it does not prove that the source is truthful or that permission exists.

Privacy and security are ongoing responsibilities. Limit logs, do not store passwords in plain text, keep API credentials out of source code, rotate exposed secrets, and review access periodically. Trustworthy systems explain their limitations and do not claim that a control provides more protection than it actually does.
