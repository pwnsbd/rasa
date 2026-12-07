; All user data lives in $INSTDIR\data (Essences, media, ~13 GB of models, private Python runtime).
; Upgrades keep it; an interactive uninstall asks whether to delete it.
!macro customRemoveFiles
  ; Park the data folder beside the install dir (same volume -> instant rename), wipe the app, restore.
  StrCpy $R8 "$INSTDIR\..\Rasa-data-parked"
  RMDir /r "$R8"
  Rename "$INSTDIR\data" "$R8"
  RMDir /r "$INSTDIR"
  CreateDirectory "$INSTDIR"
  Rename "$R8" "$INSTDIR\data"
!macroend

!macro customUnInstall
  ; Silent uninstalls (upgrades) never prompt or delete data.
  IfSilent rasa_keep_data
  MessageBox MB_YESNO|MB_ICONQUESTION|MB_DEFBUTTON2 "Also delete Rasa's data (your Essences, media, and downloaded models, several GB)?$\r$\n$\r$\nChoose No to keep it in the install folder for a future reinstall." IDNO rasa_keep_data
  RMDir /r "$INSTDIR"
  rasa_keep_data:
!macroend
