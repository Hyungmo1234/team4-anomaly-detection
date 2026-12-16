Option Explicit
Dim fso, shell, folder, script, code
Set fso = CreateObject("Scripting.FileSystemObject")
Set shell = CreateObject("Wscript.Shell")
folder = fso.GetParentFolderName(WScript.ScriptFullName)
script = fso.BuildPath(folder, "smart_agent.py")
On Error Resume Next
code = shell.Run("pyw -3 """ & script & """ --once", 0, True)
If Err.Number <> 0 Or code <> 0 Then
  Err.Clear
  shell.Run "pythonw """ & script & """ --once", 0, True
End If
