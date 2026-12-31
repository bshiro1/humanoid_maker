--!strict
--[[ Brings a character of Humanoid Maker to life in Roblox. Put this ModuleScript into ReplicatedStorage. NOT TESTED inside Studio.

	local HumanoidMaker = require(game.ReplicatedStorage.HumanoidMaker)
	local h = HumanoidMaker.new(workspace.Mara, 172)      -- the imported model, height in centimetres (height_cm in Mara.humanoid.json)
	h:LookAt(workspace.Door)                              -- eyes, neck and head follow a part, an attachment or a Vector3; nil = straight ahead
	h:SetExpression("JawDrop", 0.5)                       -- only when the head has a FaceControls object, otherwise nothing happens
	h:SetMood("happy")
	h:Destroy()
Run it in a LocalScript: the face is decoration and needs no server. ]]
local RunService = game:GetService("RunService")
local STUD = 28 -- centimetres
local MOODS: { [string]: { [string]: number } } = {
	happy = { LeftLipCornerPuller = 0.7, RightLipCornerPuller = 0.7, LeftCheekRaiser = 0.5, RightCheekRaiser = 0.5 },
	sad = { LeftLipCornerDown = 0.6, RightLipCornerDown = 0.6, LeftInnerBrowRaiser = 0.7, RightInnerBrowRaiser = 0.7 },
	angry = { LeftBrowLowerer = 0.9, RightBrowLowerer = 0.9, LeftNoseWrinkler = 0.4, RightNoseWrinkler = 0.4, LipPresser = 0.5 },
	surprised = { LeftOuterBrowRaiser = 0.9, RightOuterBrowRaiser = 0.9, LeftUpperLidRaiser = 0.7, RightUpperLidRaiser = 0.7, JawDrop = 0.4 },
	neutral = {},
}
local Character = {}
Character.__index = Character

local function bone(model: Instance, name: string): Bone?
	local b = model:FindFirstChild(name, true)
	return if b and b:IsA("Bone") then b else nil
end

function Character.new(model: Model, heightCm: number?)
	local self = setmetatable({}, Character)
	if heightCm then -- an imported file may arrive in any unit: the height decides
		model:ScaleTo(model:GetScale() * (heightCm / STUD) / model:GetExtentsSize().Y)
	end
	self.model = model
	self.head, self.neck = bone(model, "Head"), bone(model, "Neck")
	self.eyes = { bone(model, "LeftEye"), bone(model, "RightEye") }
	self.face = model:FindFirstChildWhichIsA("FaceControls", true)
	self.target = nil :: any
	self.yaw, self.pitch, self.nextBlink, self.blink = 0, 0, os.clock() + 2, -1
	self.values = {} :: { [string]: number }
	self.connection = RunService.PreSimulation:Connect(function(dt: number)
		self:_step(dt)
	end)
	return self
end

function Character.LookAt(self: any, target: any)
	self.target = target
end

function Character.SetExpression(self: any, name: string, weight: number)
	self.values[name] = math.clamp(weight, 0, 1)
end

function Character.SetMood(self: any, name: string, strength: number?)
	self.values = {}
	for k, v in MOODS[name] or {} do
		self.values[k] = v * (strength or 1)
	end
end

local function turn(b: Bone?, axisX: Vector3, x: number, axisY: Vector3, y: number)
	if not b then
		return
	end
	-- Transform sits on top of the rest pose, in the axes of the bone
	local rest = b.WorldCFrame * b.Transform:Inverse()
	local r = CFrame.fromAxisAngle(rest:VectorToObjectSpace(axisY), y) * CFrame.fromAxisAngle(rest:VectorToObjectSpace(axisX), x)
	b.Transform = r
end

function Character._step(self: any, dt: number)
	local root = self.model:GetPivot()
	local yaw, pitch = 0, 0
	local goal = self.target
	if typeof(goal) == "Instance" then
		goal = if goal:IsA("Attachment") then goal.WorldPosition elseif goal:IsA("PVInstance") then goal:GetPivot().Position else nil
	end
	if goal and self.head then
		local d = root:VectorToObjectSpace(goal - self.head.WorldPosition).Unit
		yaw, pitch = math.atan2(-d.X, -d.Z), math.asin(math.clamp(d.Y, -1, 1)) -- a Roblox model looks along -Z
	end
	local k = 1 - math.exp(-5 * dt)
	local headYaw, headPitch = math.clamp(yaw * 0.6, -1, 1), math.clamp(pitch * 0.6, -0.6, 0.6)
	self.yaw += (headYaw - self.yaw) * k
	self.pitch += (headPitch - self.pitch) * k
	local right, up = root.RightVector, root.UpVector
	turn(self.neck, right, self.pitch * 0.4, up, self.yaw * 0.4)
	turn(self.head, right, self.pitch * 0.6, up, self.yaw * 0.6)
	for _, e in self.eyes do
		turn(e, right, math.clamp(pitch - self.pitch, -0.4, 0.4), up, math.clamp(yaw - self.yaw, -0.55, 0.55))
	end
	if not self.face then
		return
	end
	if self.blink < 0 and os.clock() > self.nextBlink then
		self.blink, self.nextBlink = 0, os.clock() + 1.5 + math.random() * 5
	end
	local closed = 0
	if self.blink >= 0 then
		self.blink += dt
		closed = if self.blink < 0.07 then self.blink / 0.07 else math.max(0, 1 - (self.blink - 0.1) / 0.15)
		if self.blink > 0.25 then
			self.blink = -1
		end
	end
	for name, v in self.values do
		pcall(function()
			self.face[name] = v
		end)
	end
	self.face.LeftEyeClosed = math.max(closed, self.values.LeftEyeClosed or 0)
	self.face.RightEyeClosed = math.max(closed, self.values.RightEyeClosed or 0)
end

function Character.Destroy(self: any)
	self.connection:Disconnect()
end

return Character
