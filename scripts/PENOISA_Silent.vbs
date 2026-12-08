' Silent Windows launcher for PENOISA (zero console window!)
' Double-click this file or pin it to your taskbar/Start Menu.
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("WScript.Shell")

repoDir = fso.GetParentFolderName(fso.GetParentFolderName(WScript.ScriptFullName))
pyw = repoDir & "\.venv\Scripts\pythonw.exe"

If fso.FileExists(pyw) Then
    shell.CurrentDirectory = repoDir
    shell.Run """" & pyw & """ -m penoisa", 0, False
Else
    shell.CurrentDirectory = repoDir
    shell.Run "uv run penoisa", 0, False
End If
