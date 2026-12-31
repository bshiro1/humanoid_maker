@tool
extends EditorPlugin
## Every .glb that has a .humanoid.json beside it becomes a finished character when Godot imports it.
var reader: GLTFDocumentExtension

func _enter_tree() -> void:
	reader = preload("reader.gd").new()
	GLTFDocument.register_gltf_document_extension(reader, true)

func _exit_tree() -> void:
	GLTFDocument.unregister_gltf_document_extension(reader)
