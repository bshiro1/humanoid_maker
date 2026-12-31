// Made for characters of Humanoid Maker. One shader for the Universal and the Built-in pipeline.
Shader "Humanoid Maker/Clear"
{
    Properties
    {
        [MainTexture] _BaseMap("Colour", 2D) = "white" {}
        [MainColor] _BaseColor("Tint", Color) = (1, 1, 1, 1)
        [Normal] _BumpMap("Normal", 2D) = "bump" {}
        _BumpScale("Normal strength", Range(0, 2)) = 1
        _MaskMap("Mask (metal, occlusion, -, smoothness)", 2D) = "white" {}
        _Smoothness("Smoothness", Range(0, 1)) = 1
        _Occlusion("Occlusion", Range(0, 1)) = 1
        _Specular("Shine", Range(0, 2)) = 1
        _Wet("Front of the eye: only what it mirrors, this strong", Range(0, 2)) = 0
        _Lamp("Size of a lamp in the eye", Range(0.01, 0.2)) = 0.065
        _Lids("Sky hidden by the upper lid", Range(0, 1)) = 0.6
        [HideInInspector] _Cutoff("Alpha cutoff", Range(0, 1)) = 0
        [HideInInspector] _Cull("Cull", Float) = 2
    }
    SubShader
    {
        PackageRequirements { "com.unity.render-pipelines.universal" }
        Tags { "RenderPipeline" = "UniversalPipeline" "RenderType" = "Transparent" "Queue" = "Transparent" }
        Pass
        {
            Name "Forward"
            Tags { "LightMode" = "UniversalForward" }
            Cull [_Cull]
            Blend One OneMinusSrcAlpha
            ZWrite Off
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_CLEAR
            #pragma multi_compile _ _MAIN_LIGHT_SHADOWS _MAIN_LIGHT_SHADOWS_CASCADE _MAIN_LIGHT_SHADOWS_SCREEN
            #pragma multi_compile _ _ADDITIONAL_LIGHTS
            #pragma multi_compile_fragment _ _ADDITIONAL_LIGHT_SHADOWS
            #pragma multi_compile_fragment _ _SHADOWS_SOFT
            #pragma multi_compile_fragment _ _SCREEN_SPACE_OCCLUSION
            #pragma multi_compile _ _FORWARD_PLUS _CLUSTER_LIGHT_LOOP
            #pragma multi_compile_fog
            #pragma multi_compile_instancing
            #pragma multi_compile _ LOD_FADE_CROSSFADE
            #include "HmURP.hlsl"
            ENDHLSL
        }
    }
    SubShader
    {
        Tags { "RenderType" = "Transparent" "Queue" = "Transparent" }
        Pass
        {
            Tags { "LightMode" = "ForwardBase" }
            Cull [_Cull]
            Blend One OneMinusSrcAlpha
            ZWrite Off
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_CLEAR
            #pragma multi_compile_fwdbase
            #pragma multi_compile_fog
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
        Pass
        {
            Tags { "LightMode" = "ForwardAdd" }
            Cull [_Cull]
            Blend One One
            ZWrite Off
            HLSLPROGRAM
            #pragma target 3.5
            #pragma vertex HmVert
            #pragma fragment HmFrag
            #define HM_CLEAR
            #pragma multi_compile_fwdadd_fullshadows
            #pragma multi_compile_fog
            #include "HmBuiltin.hlsl"
            ENDHLSL
        }
    }
}
